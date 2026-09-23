"""Reconcile CMS availability (`content.available`) with the vector store.

Deactivating content in the CMS fires a webhook that enqueues a `disable` job,
which hides the document from every retrieval path. That covers the normal case,
but a webhook can be lost and could leave the store internally consistent with no
event to replay. No retrieval-side filter can detect that, because the flag it
reads is exactly the one that was never written.

This script closes that gap by comparing the two systems directly and is safe to
run repeatedly (and to schedule).

Scope: only DocumentSources whose `pgvector_table_name` matches the active
`VECTORSTORE_COLLECTION_NAME`. E2E and evaluation collections are rebuilt from
scratch by the `make seed-*-db-clean` targets and have no CMS counterpart.

Actions:
  * CMS says unavailable, store says available  -> enqueue `disable`
  * CMS says available, store says unavailable  -> reported only, unless
    --fix-reenable is passed (re-enabling costs a full re-index, so it is opt-in)
  * Indexed here but absent from the CMS        -> reported only, unless
    --delete-orphans is passed. This is content deleted in the CMS whose delete
    webhook never arrived. Deleting embeddings cannot be undone, so it is opt-in
    and guarded: it is refused when the CMS reports no entries at all, or when the
    orphans exceed 10% of the indexed sources (override with --max-deletes N).
    Either condition is what a bad CMS read looks like, and a bad read makes the
    whole corpus look orphaned.

All actions go through the indexing queue, so the worker applies them exactly as
it would a webhook-triggered job.

Usage:
    uv run python scripts/reconcile_availability.py              # dry-run
    uv run python scripts/reconcile_availability.py --apply
    uv run python scripts/reconcile_availability.py --apply --fix-reenable
    uv run python scripts/reconcile_availability.py --apply --delete-orphans
"""

from __future__ import annotations

import argparse
import asyncio
import logging

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_PAGE_SIZE = 100
_SOURCE_TYPE = "content"
# Default cap on orphan deletes, as a share of the indexed sources.
_MAX_ORPHAN_DELETE_RATIO = 0.10


def _orphan_delete_blocker(
    cms_count: int, indexed_count: int, orphan_count: int, max_deletes: int | None
) -> str | None:
    """Return why deleting orphans is refused, or None when it may proceed."""
    if cms_count == 0:
        return "the CMS reported no content entries; refusing to delete anything"
    limit = (
        max_deletes
        if max_deletes is not None
        else max(1, int(indexed_count * _MAX_ORPHAN_DELETE_RATIO))
    )
    if orphan_count > limit:
        return (
            f"{orphan_count} orphan(s) exceed the limit of {limit}; check that the "
            "CMS read is complete, then pass --max-deletes N to confirm"
        )
    return None


async def _enqueue_all(svc, rows, operation: str) -> int:
    """Enqueue `operation` for each source row; return how many jobs were created.

    Each job keeps the row's own language, which is what the worker matches on.
    """
    enqueued = 0
    for row in rows:
        job = await svc.enqueue_document(
            source_type=row.source_type,
            source_id=row.source_id,
            language=row.language,
            operation=operation,
            skip_cooldown=True,
        )
        if job is not None:
            enqueued += 1
    return enqueued


async def _fetch_cms_availability(settings) -> dict[str, bool]:
    """Return {documentId: available} for every content in the CMS.

    Projects just the two fields it needs so the payload stays small even with a
    large corpus; relations are not populated at all.
    """
    base = settings.CMS_URL.rstrip("/")
    headers = {"Authorization": f"Bearer {settings.CMS_API_TOKEN}"}
    availability: dict[str, bool] = {}

    async with httpx.AsyncClient(timeout=30) as client:
        page = 1
        while True:
            url = (
                f"{base}/api/contents"
                "?fields[0]=documentId&fields[1]=available"
                f"&pagination[page]={page}&pagination[pageSize]={_PAGE_SIZE}"
            )
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            payload = response.json()

            entries = payload.get("data") or []
            for entry in entries:
                if "attributes" in entry:  # CMS v4 shape
                    entry = {"id": entry.get("id"), **entry["attributes"]}
                doc_id = entry.get("documentId") or (
                    str(entry["id"]) if entry.get("id") is not None else None
                )
                if doc_id:
                    availability[doc_id] = entry.get("available", True) is not False

            pagination = (payload.get("meta") or {}).get("pagination") or {}
            page_count = pagination.get("pageCount")
            if not entries or page_count is None or page >= page_count:
                break
            page += 1

    logger.info("CMS reports %d content entry", len(availability))
    return availability


async def _main(
    apply: bool, fix_reenable: bool, delete_orphans: bool, max_deletes: int | None
) -> None:
    from rag_api.config import Settings
    from rag_api.models.db import (
        DocumentSource,
        DocumentSourceStatus,
        IndexingOperation,
    )
    from rag_api.services.indexing import IndexingService

    settings = Settings()
    collection = settings.VECTORSTORE_COLLECTION_NAME
    cms = await _fetch_cms_availability(settings)

    engine = create_async_engine(str(settings.DATABASE_URI))
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    to_disable: list[DocumentSource] = []
    to_reenable: list[DocumentSource] = []
    orphaned: list[DocumentSource] = []

    try:
        async with factory() as session:
            async with session.begin():
                rows = (
                    (
                        await session.execute(
                            select(DocumentSource).where(
                                DocumentSource.source_type == _SOURCE_TYPE,
                                DocumentSource.pgvector_table_name == collection,
                                DocumentSource.status != DocumentSourceStatus.ARCHIVED,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )

                for row in rows:
                    cms_available = cms.get(row.source_id)
                    if cms_available is None:
                        orphaned.append(row)
                    elif not cms_available and row.available:
                        to_disable.append(row)
                    elif cms_available and not row.available:
                        to_reenable.append(row)

            logger.info(
                "Collection %r: %d indexed source(s) - "
                "%d to hide, %d hidden but available in the CMS, %d not in the CMS",
                collection,
                len(rows),
                len(to_disable),
                len(to_reenable),
                len(orphaned),
            )
            for row in to_disable:
                logger.info("  hide      %s (%s)", row.source_id, row.title)
            for row in to_reenable:
                logger.info("  re-enable %s (%s)", row.source_id, row.title)
            for row in orphaned:
                logger.warning(
                    "  absent from CMS %s (%s) - deleting its embeddings is "
                    "destructive; pass --delete-orphans to remove it",
                    row.source_id,
                    row.title,
                )

            if not apply:
                logger.info("Dry run - nothing enqueued. Pass --apply to act.")
                return

            svc = IndexingService(db=session, vector_store=None, settings=settings)
            enqueued = await _enqueue_all(svc, to_disable, IndexingOperation.DISABLE)

            reenqueued = 0
            if fix_reenable:
                reenqueued = await _enqueue_all(
                    svc, to_reenable, IndexingOperation.REINDEX
                )
            elif to_reenable:
                logger.info(
                    "%d source(s) could be re-enabled - pass --fix-reenable to "
                    "enqueue them (each costs a full re-index)",
                    len(to_reenable),
                )

            deleted = 0
            if delete_orphans and orphaned:
                blocker = _orphan_delete_blocker(
                    cms_count=len(cms),
                    indexed_count=len(rows),
                    orphan_count=len(orphaned),
                    max_deletes=max_deletes,
                )
                if blocker:
                    logger.error("Not deleting orphans: %s", blocker)
                else:
                    deleted = await _enqueue_all(
                        svc, orphaned, IndexingOperation.DELETE
                    )

            logger.info(
                "Enqueued %d disable job(s), %d re-index job(s) and %d delete job(s)",
                enqueued,
                reenqueued,
                deleted,
            )
    finally:
        await engine.dispose()

    logger.info(
        "Done. The indexing worker will drain the queue - monitor via "
        "GET /api/v1/indexing/queue until empty."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Enqueue the jobs (default is a dry run that only reports)",
    )
    parser.add_argument(
        "--fix-reenable",
        action="store_true",
        help=(
            "Also enqueue a re-index for sources hidden here but available in "
            "the CMS. Each one pays a full re-embedding."
        ),
    )
    parser.add_argument(
        "--delete-orphans",
        action="store_true",
        help=(
            "With --apply, also enqueue a delete for sources indexed here but absent "
            "from the CMS. Irreversible; refused on an empty CMS read or above the "
            "--max-deletes limit."
        ),
    )
    parser.add_argument(
        "--max-deletes",
        type=int,
        default=None,
        help=(
            "Maximum orphans --delete-orphans may remove "
            f"(default: {int(_MAX_ORPHAN_DELETE_RATIO * 100)}%% of indexed sources)."
        ),
    )
    args = parser.parse_args()
    asyncio.run(
        _main(args.apply, args.fix_reenable, args.delete_orphans, args.max_deletes)
    )

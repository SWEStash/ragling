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
  * Indexed here but absent from the CMS        -> reported only; deleting is a
    destructive call that belongs to a human

Usage:
    uv run python scripts/reconcile_availability.py              # dry-run
    uv run python scripts/reconcile_availability.py --apply
    uv run python scripts/reconcile_availability.py --apply --fix-reenable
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


async def _main(apply: bool, fix_reenable: bool) -> None:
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
                    "  absent from CMS %s (%s) - review manually; deleting its "
                    "embeddings is destructive",
                    row.source_id,
                    row.title,
                )

            if not apply:
                logger.info("Dry run - nothing enqueued. Pass --apply to act.")
                return

            svc = IndexingService(db=session, vector_store=None, settings=settings)
            enqueued = 0
            for row in to_disable:
                job = await svc.enqueue_document(
                    source_type=row.source_type,
                    source_id=row.source_id,
                    language=row.language,
                    operation=IndexingOperation.DISABLE,
                    skip_cooldown=True,
                )
                if job is not None:
                    enqueued += 1

            reenqueued = 0
            if fix_reenable:
                for row in to_reenable:
                    job = await svc.enqueue_document(
                        source_type=row.source_type,
                        source_id=row.source_id,
                        language=row.language,
                        operation=IndexingOperation.REINDEX,
                        skip_cooldown=True,
                    )
                    if job is not None:
                        reenqueued += 1
            elif to_reenable:
                logger.info(
                    "%d source(s) could be re-enabled - pass --fix-reenable to "
                    "enqueue them (each costs a full re-index)",
                    len(to_reenable),
                )

            logger.info(
                "Enqueued %d disable job(s) and %d re-index job(s)",
                enqueued,
                reenqueued,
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
    args = parser.parse_args()
    asyncio.run(_main(args.apply, args.fix_reenable))

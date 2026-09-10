"""Force a full re-index of CMS-uploaded content in the production vector
collection.

Use this after deploying a change that alters the embedded chunk text or
the indexed metadata signal (e.g. migration 0007's metadata-aware retrieval).

Scope: only DocumentSources whose `pgvector_table_name` matches the active
`VECTORSTORE_COLLECTION_NAME` from settings are touched. E2E and evaluation
content lives in separate collections (`rag_e2e`, `rag_eval`,
`rag_user_content_eval`) and is re-built from scratch via the
`make seed-*-db-clean` targets — re-indexing them here would be wasted work.

Strategy:
1. NULL the `content_hash` column on every indexed source in the production
   collection so the skip-unchanged branch in IndexingService._handle_index
   does not short-circuit.
2. For each (source_type, source_id, language) triple, enqueue a fresh
   `index` job with `skip_cooldown=True`.

The existing indexing worker will then drain the queue, re-embedding every
chunk and re-populating `metadata_tsv` along the way.

Usage:
    uv run python scripts/reindex_all.py             # all production sources
    uv run python scripts/reindex_all.py --dry-run   # report counts only
    uv run python scripts/reindex_all.py --filter contents  # by source_type
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Optional

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


async def _main(source_type_filter: Optional[str], dry_run: bool) -> None:
    from rag_api.config import Settings
    from rag_api.models.db import (
        DocumentSource,
        DocumentSourceStatus,
        IndexingOperation,
    )
    from rag_api.services.indexing import IndexingService

    settings = Settings()
    production_collection = settings.VECTORSTORE_COLLECTION_NAME
    engine = create_async_engine(str(settings.DATABASE_URI))
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    logger.info(
        "Targeting production collection %r (skipping e2e/eval collections)",
        production_collection,
    )

    async with factory() as session:
        async with session.begin():
            stmt = select(
                DocumentSource.source_type,
                DocumentSource.source_id,
                DocumentSource.language,
            ).where(
                DocumentSource.status == DocumentSourceStatus.INDEXED,
                DocumentSource.pgvector_table_name == production_collection,
            )
            if source_type_filter:
                stmt = stmt.where(DocumentSource.source_type == source_type_filter)
            rows = (await session.execute(stmt)).all()

        if not rows:
            logger.info(
                "No indexed DocumentSources in collection %r — nothing to do",
                production_collection,
            )
            return

        logger.info("Will re-index %d source(s)", len(rows))
        if dry_run:
            for r in rows[:20]:
                logger.info("  [dry-run] %s/%s/%s", r.source_type, r.source_id, r.language)
            if len(rows) > 20:
                logger.info("  … and %d more", len(rows) - 20)
            return

        # Clear content_hash so _handle_index does not short-circuit.
        async with session.begin():
            where_clause = (
                f"WHERE status = '{DocumentSourceStatus.INDEXED.value}' "
                "AND pgvector_table_name = :collection"
            )
            params: dict = {"collection": production_collection}
            if source_type_filter:
                where_clause += " AND source_type = :source_type"
                params["source_type"] = source_type_filter
            await session.execute(
                text(f"UPDATE document_sources SET content_hash = NULL {where_clause}"),
                params,
            )
            logger.info("Cleared content_hash on %d row(s)", len(rows))

        # Enqueue per-source re-index jobs through the IndexingService so dedup
        # against existing pending|processing jobs still applies.
        # enqueue_document manages its own commit, so no explicit begin() here.
        svc = IndexingService(db=session, vector_store=None, settings=settings)
        enqueued = 0
        for r in rows:
            job = await svc.enqueue_document(
                source_type=r.source_type,
                source_id=r.source_id,
                language=r.language,
                operation=IndexingOperation.INDEX,
                skip_cooldown=True,
            )
            if job is not None:
                enqueued += 1
        logger.info("Enqueued %d re-index job(s)", enqueued)

    await engine.dispose()
    logger.info(
        "Done. The indexing worker will drain the queue — monitor via "
        "GET /api/v1/indexing/queue until empty."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--filter",
        dest="source_type",
        help="Only re-index DocumentSources with this source_type",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be done without making changes",
    )
    args = parser.parse_args()
    asyncio.run(_main(args.source_type, args.dry_run))

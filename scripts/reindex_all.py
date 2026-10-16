"""Queue a re-index of every document in the configured vector collection.

Run it after changing the embedding model, the chunking settings, or anything
else that alters what is embedded. Documents stay searchable while the worker
goes through the queue. E2E and evaluation content lives in its own collections
and is not touched.

If the new embedding model has a different number of dimensions, also set a new
VECTORSTORE_COLLECTION_NAME and pass the old one with --from-collection: a
collection has a fixed vector size.

Usage:
    uv run python scripts/reindex_all.py --dry-run
    uv run python scripts/reindex_all.py
    uv run python scripts/reindex_all.py --from-collection documents_v1
"""

import argparse
import asyncio
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


async def _main(from_collection: str | None, dry_run: bool) -> None:
    from rag_api.config import Settings
    from rag_api.models.db import DocumentSource, DocumentSourceStatus
    from rag_api.services.indexing import IndexingService

    settings = Settings()
    collection = from_collection or settings.VECTORSTORE_COLLECTION_NAME
    engine = create_async_engine(str(settings.DATABASE_URI))
    async with async_sessionmaker(bind=engine, expire_on_commit=False)() as session:
        result = await session.execute(
            select(DocumentSource).where(
                DocumentSource.status == DocumentSourceStatus.INDEXED,
                DocumentSource.pgvector_table_name == collection,
            )
        )
        docs = result.scalars().all()
        logger.info("%d indexed document(s) in %r", len(docs), collection)
        if not dry_run:
            svc = IndexingService(db=session, vector_store=None, settings=settings)
            for doc in docs:
                # Without a hash the worker cannot skip the document as unchanged.
                doc.content_hash = None
                await svc.enqueue_document(doc)
            logger.info("Queued. Follow it at GET /api/v1/indexing/queue")
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-collection", help="Collection to re-index from")
    parser.add_argument("--dry-run", action="store_true", help="Only count")
    args = parser.parse_args()
    asyncio.run(_main(args.from_collection, args.dry_run))

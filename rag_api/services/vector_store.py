"""Opening a vector collection, creating it on first use."""

import logging

from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_postgres.v2.indexes import HNSWIndex, HNSWQueryOptions
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)

# pgvector cannot index vectors longer than this.
MAX_INDEXED_DIMENSIONS = 2000

# Rows HNSW looks at per query. It also caps how many it can return, so it has to
# stay above RAG_RETRIEVAL_K * RAG_DENSE_OVERFETCH (45 by default).
HNSW_EF_SEARCH = 100


async def open_vector_store(
    engine: AsyncEngine, embeddings: Embeddings, collection: str, dimensions: int
) -> PGVectorStore:
    pg_engine = PGEngine.from_engine(engine)
    async with engine.connect() as conn:
        exists = await conn.scalar(
            text("SELECT to_regclass(:name) IS NOT NULL"), {"name": f'"{collection}"'}
        )
    if not exists:
        await pg_engine.ainit_vectorstore_table(collection, dimensions)

    store = await PGVectorStore.create(
        pg_engine,
        embeddings,
        collection,
        index_query_options=HNSWQueryOptions(ef_search=HNSW_EF_SEARCH),
    )
    if dimensions > MAX_INDEXED_DIMENSIONS:
        logger.warning(
            "%d-dimension embeddings cannot be indexed; every search will scan the "
            "whole collection. Consider AI_SERVICE_EMBEDDING_DIMENSIONS <= %d.",
            dimensions,
            MAX_INDEXED_DIMENSIONS,
        )
    elif not await store.ais_valid_index():
        await store.aapply_vector_index(HNSWIndex())
    return store

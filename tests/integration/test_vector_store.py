from uuid import uuid4

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import text

from rag_api.services.vector_store import open_vector_store

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(("dimensions", "indexed"), [(8, True), (2001, False)])
async def test_open_creates_collection_once(
    pg_async_engine, create_custom_schema, dimensions, indexed
):
    name = f"it_{uuid4().hex[:8]}"
    embeddings = DeterministicFakeEmbedding(size=dimensions)
    try:
        for _ in range(2):  # the second start must find everything in place
            store = await open_vector_store(
                pg_async_engine, embeddings, name, dimensions
            )
        await store.aadd_texts(["attention", "dropout"])
        assert len(await store.asimilarity_search("attention", k=2)) == 2
        async with pg_async_engine.connect() as conn:
            indexes = await conn.scalars(
                text("SELECT indexdef FROM pg_indexes WHERE tablename = :t"),
                {"t": name},
            )
            assert any("USING hnsw" in i for i in indexes.all()) is indexed
    finally:
        async with pg_async_engine.begin() as conn:
            await conn.execute(text(f"DROP TABLE IF EXISTS {name}"))

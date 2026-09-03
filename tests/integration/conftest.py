"""
Shared fixtures for integration tests.

Extracted from test_indexing_db.py so they can be reused across integration
test files (webhook, queue, pipeline tests).
"""

from unittest.mock import AsyncMock
from unittest.mock import patch as mock_patch

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_api.models.db import (
    DocumentChunk,
    DocumentSource,
    EmbeddingModel,
    IndexingQueue,
)

# All test source_ids share this prefix so the safety-net sweep in
# cleanup_source can catch orphans even if a test crashes before registering.
_IDX_PREFIX = "test-idx-"


# ---------------------------------------------------------------------------
# Langfuse tracing kill-switch (autouse)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _disable_langfuse_tracing_for_integration():
    """Keep the integration suite off the network and out of the Langfuse project.

    test_langfuse.py builds a *real* v4 CallbackHandler on every
    ChatSession.ask() (rag_api/services/chat.py:1093-1096 is not patched there).
    With real LANGFUSE_* credentials in .env that would ship integration traffic
    into the live project, tagged with the same environment as real dev traffic.

    LANGFUSE_TRACING_ENABLED=false makes those handlers inert. Langfuse.create_trace_id()
    is a static method, so ask() still returns a real trace-id string and the
    assertions in this suite are unaffected.
    """
    mp = pytest.MonkeyPatch()
    mp.setenv("LANGFUSE_TRACING_ENABLED", "false")
    yield
    mp.undo()


# ---------------------------------------------------------------------------
# Language detection mock (autouse)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_generate_summary_with_language():
    """Patch generate_summary_with_language for all integration tests.

    Integration tests mock all external I/O (LLM, CMS, Docling). This fixture
    prevents the language detection call from reaching the real chat_model_nano.
    Default language 'es' matches the CMS locale used in most test jobs.
    Tests that exercise English FTS can add an inner patch override returning
    language='en' inside their own with-patch block.
    """
    from rag_api.services.ai import SummaryWithLanguage

    with mock_patch(
        "rag_api.services.indexing.generate_summary_with_language",
        AsyncMock(return_value=SummaryWithLanguage(summary="", language="es")),
    ):
        yield


# ---------------------------------------------------------------------------
# Database session fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def indexing_db_session(pg_async_engine, create_custom_schema):
    """
    Per-test async session that COMMITS — required because IndexingService
    calls db.commit() internally and the vector store uses a separate connection.

    Cleanup is explicit: each test deletes its own rows in teardown via
    the returned cleanup registry.

    The session is explicitly closed before teardown so that cleanup_source
    can acquire locks on rows committed by this session.
    """
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    async with factory() as session:
        yield session


@pytest.fixture
async def indexing_vector_store(pg_engine_v2, mock_embedding_model):
    """
    Real PGVectorStore connected to the test database (v2 API).
    Rows are cleaned up surgically by cleanup_source in teardown.
    """
    from langchain_postgres import PGVectorStore

    return await PGVectorStore.create(
        pg_engine_v2, mock_embedding_model, "rag_int_test"
    )


# ---------------------------------------------------------------------------
# Cleanup fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def cleanup_source(pg_async_engine, indexing_db_session):
    """
    Tracks (source_type, source_id) pairs registered before test data is created.
    Teardown deletes DocumentChunk rows, their rag_int_test (pgvector)
    counterparts by langchain_id, and DocumentSource rows — all in a single
    atomic async transaction.

    Depends on indexing_db_session so it is available for closing before
    cleanup runs — avoids row-lock deadlocks between the test session and
    the cleanup session.

    Safety net: also sweeps any DocumentSource rows whose source_id starts
    with _IDX_PREFIX, catching orphans left by crashed tests.
    """
    tracked: list[tuple[str, str]] = []
    yield tracked

    # Close the test session first so its connection releases any row locks
    await indexing_db_session.close()

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)

    async with factory() as session:
        async with session.begin():
            # Collect DocumentSource IDs from explicit tracking
            ds_ids: set[int] = set()
            for source_type, source_id in tracked:
                result = await session.execute(
                    select(DocumentSource.id).where(
                        DocumentSource.source_type == source_type,
                        DocumentSource.source_id == source_id,
                    )
                )
                ds_ids.update(result.scalars().all())

            # Safety-net sweep: catch any orphans with the test prefix
            sweep = await session.execute(
                select(DocumentSource.id).where(
                    DocumentSource.source_id.like(f"{_IDX_PREFIX}%")
                )
            )
            ds_ids.update(sweep.scalars().all())

            # Delete queue rows, chunks, then sources (respects FK order)
            all_chunk_ids: list[str] = []
            for ds_id in ds_ids:
                await session.execute(
                    delete(IndexingQueue).where(
                        IndexingQueue.document_source_id == ds_id
                    )
                )
                chunk_result = await session.execute(
                    select(DocumentChunk.id).where(
                        DocumentChunk.document_source_id == ds_id
                    )
                )
                all_chunk_ids.extend(str(cid) for cid in chunk_result.scalars().all())
                await session.execute(
                    delete(DocumentChunk).where(
                        DocumentChunk.document_source_id == ds_id
                    )
                )
                await session.execute(
                    delete(DocumentSource).where(DocumentSource.id == ds_id)
                )

            # Delete pgvector rows in the same transaction (raw SQL)
            for cid in all_chunk_ids:
                await session.execute(
                    text("DELETE FROM rag_int_test WHERE langchain_id::text = :id"),
                    {"id": cid},
                )


@pytest.fixture
async def cleanup_queue(pg_async_engine, indexing_db_session):
    """
    Tracks IndexingQueue IDs created during a test and deletes them in teardown.
    Tests append job IDs to the yielded list; teardown removes them atomically.

    Safety net: also sweeps any IndexingQueue rows whose source_id starts
    with _IDX_PREFIX.
    """
    tracked_ids: list = []
    yield tracked_ids

    await indexing_db_session.close()

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)

    async with factory() as session:
        async with session.begin():
            # Delete explicitly tracked jobs
            for job_id in tracked_ids:
                await session.execute(
                    delete(IndexingQueue).where(IndexingQueue.id == job_id)
                )

            # Safety-net sweep: catch orphans with the test prefix
            await session.execute(
                delete(IndexingQueue).where(
                    IndexingQueue.source_id.like(f"{_IDX_PREFIX}%")
                )
            )


# ---------------------------------------------------------------------------
# Embedding model fixture
# ---------------------------------------------------------------------------


@pytest.fixture
async def embedding_model_row(pg_async_engine, create_custom_schema):
    """
    Ensure exactly one active EmbeddingModel row exists.
    Yields the model; deletes it in teardown unless it already existed.
    """
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    inserted = False

    async with factory() as session:
        async with session.begin():
            result = await session.execute(
                select(EmbeddingModel).where(EmbeddingModel.is_active.is_(True))
            )
            model = result.scalar_one_or_none()
            if model is None:
                model = EmbeddingModel(
                    provider="test",
                    model_name="test-embedding-3-small",
                    dimensions=1536,
                    is_active=True,
                )
                session.add(model)
                await session.flush()
                inserted = True
            model_id = model.id

    yield model_id

    if inserted:
        async with factory() as session:
            async with session.begin():
                await session.execute(
                    delete(EmbeddingModel).where(EmbeddingModel.id == model_id)
                )


# ---------------------------------------------------------------------------
# Indexing service fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def indexing_service(
    indexing_db_session,
    indexing_vector_store,
    settings,
):
    """IndexingService wired to real DB + real vector store + test settings."""
    from rag_api.services.indexing import IndexingService

    return IndexingService(
        db=indexing_db_session,
        vector_store=indexing_vector_store,
        settings=settings,
    )

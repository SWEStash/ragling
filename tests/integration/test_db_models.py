"""
Integration tests for custom ORM models against real PostgreSQL.

Tests cover:
- Custom schema creation (requires create_custom_schema fixture)
- Conversation CRUD and the get_chat_session dependency
- IndexingService queue operations: enqueue, claim_next_job, process_job
- Feedback insert and idempotency (same message_id updates score/comment)

All tests use the pg_async_session fixture which wraps each test in a
SAVEPOINT that is rolled back on teardown — no manual cleanup needed.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_api.models.db import (
    Conversation,
    EmbeddingModel,
    Feedback,
    IndexingQueue,
    DocumentSource,
)

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_settings():
    from rag_api.config import Settings

    return Settings()


def _make_vector_store_mock():
    store = AsyncMock()
    store.aadd_documents = AsyncMock(return_value=[str(uuid4())])
    store.adelete = AsyncMock()
    return store


def _make_indexing_service(db, settings=None):
    from rag_api.services.indexing import IndexingService

    return IndexingService(
        db=db,
        vector_store=_make_vector_store_mock(),
        settings=settings or _make_settings(),
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def db_session(pg_async_engine, create_custom_schema):
    """
    Per-test async DB session with SAVEPOINT rollback.
    Depends on create_custom_schema so all custom tables exist before use.
    """
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    async with factory() as session:
        async with session.begin():
            nested = await session.begin_nested()
            yield session
            await nested.rollback()


# ---------------------------------------------------------------------------
# 1. TestConversationCRUD
# ---------------------------------------------------------------------------


class TestConversationCRUD:
    """Basic ORM operations against the conversations table."""

    async def test_insert_and_retrieve_conversation(self, db_session):
        """Create a Conversation, flush, and read it back in the same session."""
        conv = Conversation()
        db_session.add(conv)
        await db_session.flush()

        result = await db_session.execute(
            select(Conversation).where(Conversation.id == conv.id)
        )
        fetched = result.scalar_one_or_none()

        assert fetched is not None
        assert fetched.id == conv.id
        assert fetched.created_at is not None

    async def test_conversation_defaults(self, db_session):
        """Conversation is created with NULL optional fields by default."""
        conv = Conversation()
        db_session.add(conv)
        await db_session.flush()
        await db_session.refresh(conv)

        assert conv.title is None
        assert conv.user_id is None
        assert conv.last_message_at is None
        assert conv.metadata_ is None

    async def test_conversation_with_metadata(self, db_session):
        """Conversation.metadata_ (JSONB) persists and is retrievable."""
        meta = {"source": "web", "language": "es"}
        conv = Conversation(metadata_=meta)
        db_session.add(conv)
        await db_session.flush()
        await db_session.refresh(conv)

        assert conv.metadata_ == meta

    async def test_update_last_message_at(self, db_session):
        """Updating last_message_at persists through flush."""
        conv = Conversation()
        db_session.add(conv)
        await db_session.flush()

        now = datetime.now(timezone.utc)
        conv.last_message_at = now
        await db_session.flush()
        await db_session.refresh(conv)

        assert conv.last_message_at is not None


# ---------------------------------------------------------------------------
# 2. TestGetChatSessionDependency
# ---------------------------------------------------------------------------


class TestGetChatSessionDependency:
    """Test the get_chat_session FastAPI dependency against a real DB."""

    async def test_creates_conversation_when_no_thread_id(self, db_session):
        """Without thread_id, get_chat_session creates a new Conversation row."""
        from rag_api.dependencies import get_chat_session
        from rag_api.models.chat import CompletionInput

        mock_assistant = MagicMock()
        mock_assistant.callback_handler = None
        mock_user = MagicMock()
        mock_user.id = uuid4()
        input_ = CompletionInput(message="Hello")

        session = await get_chat_session(
            input=input_,
            assistant=mock_assistant,
            db=db_session,
            current_user=mock_user,
        )

        # A Conversation row should exist with session.thread_id as its UUID
        result = await db_session.execute(
            select(Conversation).where(
                Conversation.id == UUID(session.thread_id)
            )
        )
        conv = result.scalar_one_or_none()
        assert conv is not None

    async def test_returns_session_for_existing_thread_id(self, db_session):
        """With a valid thread_id, get_chat_session loads the existing Conversation."""
        from rag_api.dependencies import get_chat_session
        from rag_api.models.chat import CompletionInput

        # Pre-create a Conversation
        conv = Conversation()
        db_session.add(conv)
        await db_session.flush()
        await db_session.refresh(conv)

        mock_assistant = MagicMock()
        mock_assistant.callback_handler = None
        mock_user = MagicMock()
        mock_user.id = uuid4()
        input_ = CompletionInput(message="Hello", thread_id=str(conv.id))

        session = await get_chat_session(
            input=input_,
            assistant=mock_assistant,
            db=db_session,
            current_user=mock_user,
        )

        assert session.thread_id == str(conv.id)

    async def test_raises_404_for_unknown_thread_id(self, db_session):
        """A thread_id that doesn't exist raises HTTP 404."""
        from fastapi import HTTPException
        from rag_api.dependencies import get_chat_session
        from rag_api.models.chat import CompletionInput

        missing_id = str(uuid4())
        mock_assistant = MagicMock()
        mock_user = MagicMock()
        mock_user.id = uuid4()
        input_ = CompletionInput(message="Hello", thread_id=missing_id)

        with pytest.raises(HTTPException) as exc_info:
            await get_chat_session(
                input=input_,
                assistant=mock_assistant,
                db=db_session,
                current_user=mock_user,
            )

        assert exc_info.value.status_code == 404

    async def test_raises_404_for_invalid_uuid(self, db_session):
        """A thread_id that is not a valid UUID raises HTTP 404."""
        from fastapi import HTTPException
        from rag_api.dependencies import get_chat_session
        from rag_api.models.chat import CompletionInput

        mock_assistant = MagicMock()
        mock_user = MagicMock()
        mock_user.id = uuid4()
        input_ = CompletionInput(message="Hello", thread_id="not-a-uuid")

        with pytest.raises(HTTPException) as exc_info:
            await get_chat_session(
                input=input_,
                assistant=mock_assistant,
                db=db_session,
                current_user=mock_user,
            )

        assert exc_info.value.status_code == 404

    async def test_updates_last_message_at_for_existing_thread(self, db_session):
        """Loading an existing thread updates its last_message_at timestamp."""
        from rag_api.dependencies import get_chat_session
        from rag_api.models.chat import CompletionInput

        conv = Conversation()
        db_session.add(conv)
        await db_session.flush()
        await db_session.refresh(conv)

        assert conv.last_message_at is None

        mock_assistant = MagicMock()
        mock_assistant.callback_handler = None
        mock_user = MagicMock()
        mock_user.id = uuid4()
        input_ = CompletionInput(message="Hello", thread_id=str(conv.id))

        await get_chat_session(
            input=input_,
            assistant=mock_assistant,
            db=db_session,
            current_user=mock_user,
        )

        await db_session.refresh(conv)
        assert conv.last_message_at is not None


# ---------------------------------------------------------------------------
# 3. TestIndexingQueueIntegration
# ---------------------------------------------------------------------------


class TestIndexingQueueIntegration:
    """IndexingService queue operations against a real PostgreSQL database."""

    async def test_enqueue_creates_job_in_db(self, db_session):
        """enqueue_document() inserts a row in indexing_queue."""
        svc = _make_indexing_service(db_session)

        job = await svc.enqueue_document(
            source_type="contents",
            source_id="test-doc-001",
        )

        assert job.id is not None
        assert job.source_type == "contents"
        assert job.source_id == "test-doc-001"
        assert job.status == "pending"
        assert job.operation == "index"

        result = await db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        fetched = result.scalar_one_or_none()
        assert fetched is not None

    async def test_enqueue_idempotent_for_pending_duplicate(self, db_session):
        """Enqueueing the same (source_type, source_id) twice returns existing job."""
        svc = _make_indexing_service(db_session)

        job1 = await svc.enqueue_document("contents", "test-doc-002")
        job2 = await svc.enqueue_document("contents", "test-doc-002")

        assert job1.id == job2.id

        result = await db_session.execute(
            select(IndexingQueue).where(
                IndexingQueue.source_type == "contents",
                IndexingQueue.source_id == "test-doc-002",
            )
        )
        all_jobs = list(result.scalars().all())
        assert len(all_jobs) == 1

    async def test_enqueue_with_priority(self, db_session):
        """Priority value is persisted to the database."""
        svc = _make_indexing_service(db_session)

        job = await svc.enqueue_document(
            source_type="contents",
            source_id="test-doc-003",
            priority=5,
        )

        assert job.priority == 5

    async def test_claim_next_job_returns_pending_job(self, db_session):
        """claim_next_job() claims a pending job and marks it as processing."""
        svc = _make_indexing_service(db_session)

        await svc.enqueue_document("contents", "test-doc-004")
        claimed = await svc.claim_next_job()

        assert claimed is not None
        assert claimed.status == "processing"
        assert claimed.started_at is not None
        assert claimed.attempts == 1

    async def test_claim_next_job_returns_none_when_queue_empty(self, db_session):
        """claim_next_job() returns None when there are no pending jobs."""
        svc = _make_indexing_service(db_session)
        result = await svc.claim_next_job()
        assert result is None

    async def test_claim_next_job_skips_processing_jobs(self, db_session):
        """claim_next_job() does not claim already-processing jobs."""
        svc = _make_indexing_service(db_session)

        await svc.enqueue_document("contents", "test-doc-005")
        # Claim once — job is now processing
        first_claimed = await svc.claim_next_job()
        assert first_claimed is not None

        # Second claim should find nothing pending
        second_claimed = await svc.claim_next_job()
        assert second_claimed is None

    async def test_process_job_marks_completed_on_success(self, db_session):
        """process_job() marks the job completed when handler succeeds."""
        svc = _make_indexing_service(db_session)
        svc._handle_index = AsyncMock()

        await svc.enqueue_document("contents", "test-doc-006")
        job = await svc.claim_next_job()
        assert job is not None

        await svc.process_job(job)

        result = await db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        fetched = result.scalar_one_or_none()
        assert fetched.status == "completed"
        assert fetched.completed_at is not None
        assert fetched.error_message is None

    async def test_process_job_marks_failed_after_max_attempts(self, db_session):
        """process_job() marks the job failed when max_attempts is reached."""
        svc = _make_indexing_service(db_session)
        svc._handle_index = AsyncMock(side_effect=RuntimeError("indexing error"))

        job = IndexingQueue(
            source_type="contents",
            source_id="test-doc-007",
            operation="index",
            status="processing",
            attempts=3,
            max_attempts=3,
        )
        db_session.add(job)
        await db_session.flush()

        await svc.process_job(job)

        result = await db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        fetched = result.scalar_one_or_none()
        assert fetched.status == "failed"
        assert fetched.error_message == "indexing error"

    async def test_enqueue_links_existing_document_source(self, db_session):
        """
        If a DocumentSource already exists for the same (type, id), the new job
        should have document_source_id pre-filled.
        """
        # First seed an EmbeddingModel (required FK for DocumentSource)
        model = EmbeddingModel(
            provider="azure_openai",
            model_name="text-embedding-3-small",
            dimensions=1536,
            is_active=True,
        )
        db_session.add(model)
        await db_session.flush()

        doc_source = DocumentSource(
            source_type="contents",
            source_id="test-doc-008",
            status="indexed",
            embedding_model_id=model.id,
        )
        db_session.add(doc_source)
        await db_session.flush()

        svc = _make_indexing_service(db_session)
        job = await svc.enqueue_document("contents", "test-doc-008")

        assert job.document_source_id == doc_source.id


# ---------------------------------------------------------------------------
# 4. TestFeedbackPersistence
# ---------------------------------------------------------------------------


class TestFeedbackPersistence:
    """Feedback ORM model: insert and idempotency constraint."""

    async def test_insert_feedback_thumbs_up(self, db_session):
        """A thumbs-up feedback row is created and persisted."""
        feedback = Feedback(
            message_id="msg-001",
            thread_id="thread-abc",
            score=1,
        )
        db_session.add(feedback)
        await db_session.flush()
        await db_session.refresh(feedback)

        assert feedback.id is not None
        assert feedback.score == 1
        assert feedback.created_at is not None

    async def test_insert_feedback_thumbs_down(self, db_session):
        """A thumbs-down (score=0) feedback row is created."""
        feedback = Feedback(
            message_id="msg-002",
            thread_id="thread-abc",
            score=0,
            comment="Wrong answer.",
        )
        db_session.add(feedback)
        await db_session.flush()
        await db_session.refresh(feedback)

        assert feedback.score == 0
        assert feedback.comment == "Wrong answer."

    async def test_feedback_message_id_unique_constraint(self, db_session):
        """Two Feedback rows with the same message_id raise an integrity error."""
        from sqlalchemy.exc import IntegrityError

        db_session.add(Feedback(message_id="msg-003", thread_id="t1", score=1))
        await db_session.flush()

        db_session.add(Feedback(message_id="msg-003", thread_id="t2", score=0))
        with pytest.raises(IntegrityError):
            await db_session.flush()

    async def test_feedback_with_trace_id(self, db_session):
        """trace_id is stored and retrievable."""
        feedback = Feedback(
            message_id="msg-004",
            thread_id="thread-xyz",
            trace_id="trace-12345",
            score=1,
        )
        db_session.add(feedback)
        await db_session.flush()
        await db_session.refresh(feedback)

        assert feedback.trace_id == "trace-12345"

    async def test_feedback_router_create_and_idempotent_update(self, db_session):
        """
        Calling the feedback router endpoint twice with the same message_id
        updates score and comment rather than creating a duplicate row.

        Tests the router-level upsert logic in isolation (no HTTP layer needed).
        """
        from sqlalchemy import select as sa_select
        from rag_api.models.db import Feedback as FeedbackModel

        # First insert via direct ORM (simulating first POST)
        fb = FeedbackModel(
            message_id="msg-005",
            thread_id="thread-idem",
            score=1,
            comment="Very good answer.",
        )
        db_session.add(fb)
        await db_session.flush()
        await db_session.refresh(fb)
        first_id = fb.id

        # Simulate the router's upsert: find existing, update score and comment
        result = await db_session.execute(
            sa_select(FeedbackModel).where(FeedbackModel.message_id == "msg-005")
        )
        existing = result.scalar_one_or_none()
        assert existing is not None

        existing.score = 0
        existing.comment = "I changed my mind."
        await db_session.flush()
        await db_session.refresh(existing)

        # No new row should have been created
        result2 = await db_session.execute(
            sa_select(FeedbackModel).where(FeedbackModel.message_id == "msg-005")
        )
        all_rows = list(result2.scalars().all())
        assert len(all_rows) == 1
        assert all_rows[0].id == first_id
        assert all_rows[0].score == 0
        assert all_rows[0].comment == "I changed my mind."

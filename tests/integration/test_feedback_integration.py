"""
Integration tests for the feedback service against real PostgreSQL.

Covers:
- upsert_feedback() creates a Feedback row via the service function
- upsert_feedback() is idempotent: same message_id updates rather than duplicates
- ext_score_id is updated when the observability backend returns an ID
- Scope and trace_id fields are persisted correctly
"""

from datetime import UTC
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_api.models.db import Feedback
from rag_api.models.feedback import FeedbackInput

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def fb_session(pg_async_engine, create_custom_schema):
    """Per-test async session with SAVEPOINT rollback.

    Replaces commit() with flush() so service code that calls db.commit()
    does not close the outer transaction, allowing SAVEPOINT rollback cleanup.
    """
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    async with factory() as session:
        conn = await session.connection()
        await conn.begin_nested()
        _real_commit = session.commit
        session.commit = session.flush
        try:
            yield session
        finally:
            session.commit = _real_commit
            await conn.rollback()


# ---------------------------------------------------------------------------
# 1. TestUpsertFeedbackService
# ---------------------------------------------------------------------------


class TestUpsertFeedbackService:
    """upsert_feedback() service function against a real DB session."""

    async def test_upsert_feedback_creates_row(self, fb_session):
        """upsert_feedback() inserts a new Feedback row when message_id is new."""
        from rag_api.services.feedback import upsert_feedback

        body = FeedbackInput(
            message_id=f"msg-{uuid4().hex[:8]}",
            thread_id=f"thread-{uuid4().hex[:8]}",
            score=1,
        )
        result = await upsert_feedback(fb_session, body)

        assert result.id is not None
        assert result.message_id == body.message_id
        assert result.thread_id == body.thread_id
        assert result.score == 1
        assert result.created_at is not None

    async def test_upsert_feedback_updates_existing_on_same_message_id(
        self, fb_session
    ):
        """Calling upsert_feedback() twice with the same message_id updates, not duplicates."""
        from rag_api.services.feedback import upsert_feedback

        msg_id = f"msg-{uuid4().hex[:8]}"
        thread_id = f"thread-{uuid4().hex[:8]}"

        first_body = FeedbackInput(message_id=msg_id, thread_id=thread_id, score=1)
        first = await upsert_feedback(fb_session, first_body)

        second_body = FeedbackInput(
            message_id=msg_id,
            thread_id=thread_id,
            score=0,
            comment="I changed my mind.",
        )
        second = await upsert_feedback(fb_session, second_body)

        # Same row — ids must match
        assert first.id == second.id
        assert second.score == 0
        assert second.comment == "I changed my mind."

        # Only one row in DB
        rows = (
            (
                await fb_session.execute(
                    select(Feedback).where(Feedback.message_id == msg_id)
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1

    async def test_upsert_feedback_persists_trace_id(self, fb_session):
        """trace_id is stored on the Feedback row and returned."""
        from rag_api.services.feedback import upsert_feedback

        body = FeedbackInput(
            message_id=f"msg-{uuid4().hex[:8]}",
            thread_id=f"thread-{uuid4().hex[:8]}",
            trace_id="trace-abc123",
            score=1,
        )
        result = await upsert_feedback(fb_session, body)

        assert result.trace_id == "trace-abc123"

    async def test_upsert_feedback_returns_feedback_object(self, fb_session):
        """upsert_feedback() returns a Feedback ORM instance with all fields."""
        from rag_api.services.feedback import upsert_feedback

        body = FeedbackInput(
            message_id=f"msg-{uuid4().hex[:8]}",
            thread_id=f"thread-{uuid4().hex[:8]}",
            score=0,
            comment="It was not useful.",
            feedback_scope="conversation",
        )
        result = await upsert_feedback(fb_session, body)

        assert isinstance(result, Feedback)
        assert result.feedback_scope == "conversation"
        assert result.comment == "It was not useful."

    async def test_upsert_feedback_updates_trace_id_on_second_call(self, fb_session):
        """Second upsert with a new trace_id overwrites the first."""
        from rag_api.services.feedback import upsert_feedback

        msg_id = f"msg-{uuid4().hex[:8]}"
        thread_id = f"thread-{uuid4().hex[:8]}"

        await upsert_feedback(
            fb_session,
            FeedbackInput(
                message_id=msg_id, thread_id=thread_id, score=1, trace_id="trace-old"
            ),
        )
        result = await upsert_feedback(
            fb_session,
            FeedbackInput(
                message_id=msg_id, thread_id=thread_id, score=0, trace_id="trace-new"
            ),
        )

        assert result.trace_id == "trace-new"

    async def test_upsert_feedback_scope_defaults_to_message(self, fb_session):
        """Default feedback_scope is 'message' when not specified."""
        from rag_api.services.feedback import upsert_feedback

        body = FeedbackInput(
            message_id=f"msg-{uuid4().hex[:8]}",
            thread_id=f"thread-{uuid4().hex[:8]}",
            score=1,
        )
        result = await upsert_feedback(fb_session, body)

        assert result.feedback_scope == "message"


# ---------------------------------------------------------------------------
# 2. TestObservabilityBackgroundTask
# ---------------------------------------------------------------------------


class TestObservabilityBackgroundTask:
    """post_observability_score() background task: ext_score_id write-back."""

    async def test_null_backend_does_not_update_ext_score_id(self, fb_session):
        """NullBackend returns None; ext_score_id stays NULL in the DB."""
        from rag_api.services.feedback import NullBackend, upsert_feedback

        body = FeedbackInput(
            message_id=f"msg-{uuid4().hex[:8]}",
            thread_id=f"thread-{uuid4().hex[:8]}",
            score=1,
        )
        feedback = await upsert_feedback(fb_session, body)

        backend = NullBackend()
        result = backend.post_score(
            trace_id="trace-xyz",
            score=1,
            comment=None,
            idempotency_key=str(feedback.id),
        )

        assert result is None
        # ext_score_id was never set
        await fb_session.refresh(feedback)
        assert feedback.ext_score_id is None

    async def test_langfuse_backend_returns_idempotency_key(self):
        """LangfuseBackend.post_score() returns the idempotency_key as ext_score_id."""
        from rag_api.services.feedback import LangfuseBackend

        mock_lf = MagicMock()
        mock_lf.create_score = MagicMock()
        mock_lf.flush = MagicMock()

        with patch("langfuse.Langfuse", return_value=mock_lf):
            from rag_api.config import Settings

            settings = Settings()
            backend = LangfuseBackend(settings)

        feedback_id = str(uuid4())
        result = backend.post_score(
            trace_id="trace-123",
            score=1,
            comment="Good answer",
            idempotency_key=feedback_id,
        )

        assert result == feedback_id
        mock_lf.create_score.assert_called_once()
        mock_lf.flush.assert_called_once()

    async def test_observability_backend_protocol_satisfied_by_null(self):
        """NullBackend satisfies the ObservabilityBackend protocol (runtime_checkable)."""
        from rag_api.services.feedback import NullBackend, ObservabilityBackend

        backend = NullBackend()
        assert isinstance(backend, ObservabilityBackend)

    async def test_observability_backend_protocol_satisfied_by_langfuse(self):
        """LangfuseBackend satisfies the ObservabilityBackend protocol."""
        from rag_api.services.feedback import LangfuseBackend, ObservabilityBackend

        mock_lf = MagicMock()
        with patch("langfuse.Langfuse", return_value=mock_lf):
            from rag_api.config import Settings

            backend = LangfuseBackend(Settings())

        assert isinstance(backend, ObservabilityBackend)


# ---------------------------------------------------------------------------
# 3. TestFeedbackHTTPEndpoint (via async_client with mocked DB)
# ---------------------------------------------------------------------------


class TestFeedbackHTTPEndpoint:
    """Feedback HTTP endpoint tests using the existing async_client fixture."""

    async def test_post_feedback_returns_201(self, async_client):
        """POST /api/v1/feedback/ returns 201 with a valid FeedbackResponse."""
        msg_id = f"msg-{uuid4().hex[:8]}"
        thread_id = f"thread-{uuid4().hex[:8]}"

        # Prepare mock DB response (async_client uses a mock DB)
        from datetime import datetime

        from rag_api.models.db import Feedback as FeedbackModel

        mock_feedback = FeedbackModel(
            message_id=msg_id,
            thread_id=thread_id,
            score=1,
        )
        mock_feedback.id = uuid4()
        mock_feedback.created_at = datetime.now(UTC)
        mock_feedback.feedback_scope = "message"
        mock_feedback.comment = None

        with (
            patch("rag_api.routers.feedback.require_own_conversation", AsyncMock()),
            patch(
                "rag_api.routers.feedback.upsert_feedback",
                AsyncMock(return_value=mock_feedback),
            ),
        ):
            response = await async_client.post(
                "/api/v1/feedback/",
                json={
                    "message_id": msg_id,
                    "thread_id": thread_id,
                    "score": 1,
                },
            )

        assert response.status_code == 201
        data = response.json()
        assert data["message_id"] == msg_id
        assert data["score"] == 1

    async def test_post_feedback_invalid_score_returns_422(self, async_client):
        """POST /api/v1/feedback/ with score=2 returns 422 Unprocessable Entity."""
        response = await async_client.post(
            "/api/v1/feedback/",
            json={
                "message_id": "msg-abc",
                "thread_id": "thread-abc",
                "score": 2,  # invalid: must be 0 or 1
            },
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# 4. TestFeedbackOwnershipIDOR
# ---------------------------------------------------------------------------


class TestFeedbackOwnershipIDOR:
    """Feedback can only be read and written by the owner of the conversation."""

    async def test_get_feedback_returns_404_for_non_owner(self, fb_session):
        from fastapi import HTTPException

        from rag_api.models.db import Conversation, Feedback, User
        from rag_api.routers.feedback import get_feedback

        owner = User(external_id=f"owner-{uuid4().hex[:8]}")
        attacker = User(external_id=f"attacker-{uuid4().hex[:8]}")
        fb_session.add_all([owner, attacker])
        await fb_session.flush()

        conv = Conversation(user_id=owner.id, title="owned")
        fb_session.add(conv)
        await fb_session.flush()

        msg_id = f"msg-{uuid4().hex[:8]}"
        fb = Feedback(
            message_id=msg_id,
            thread_id=str(conv.id),
            score=1,
            comment="secret",
        )
        fb_session.add(fb)
        await fb_session.flush()

        # Owner can read it
        result = await get_feedback(
            message_id=msg_id, db=fb_session, current_user=owner
        )
        assert result.message_id == msg_id

        # Attacker gets 404 (no existence oracle)
        with pytest.raises(HTTPException) as exc:
            await get_feedback(message_id=msg_id, db=fb_session, current_user=attacker)
        assert exc.value.status_code == 404

    async def test_only_the_owner_can_write_feedback(self, fb_session):
        from fastapi import BackgroundTasks, HTTPException
        from sqlalchemy import select

        from rag_api.models.db import Conversation, Feedback, User
        from rag_api.routers.feedback import create_feedback

        owner = User(external_id=f"owner-{uuid4().hex[:8]}")
        other = User(external_id=f"other-{uuid4().hex[:8]}")
        fb_session.add_all([owner, other])
        await fb_session.flush()
        mine = Conversation(user_id=owner.id, title="owner's")
        theirs = Conversation(user_id=other.id, title="other's")
        fb_session.add_all([mine, theirs])
        await fb_session.flush()
        message_id = f"msg-{uuid4().hex[:8]}"

        async def post(user, conversation_id, score):
            return await create_feedback(
                body=FeedbackInput(
                    message_id=message_id, thread_id=str(conversation_id), score=score
                ),
                background_tasks=BackgroundTasks(),
                db=fb_session,
                current_user=user,
            )

        assert (await post(owner, mine.id, 1)).score == 1

        # Neither naming the owner's conversation nor passing off one's own works.
        for conversation in (mine, theirs):
            with pytest.raises(HTTPException) as exc:
                await post(other, conversation.id, 0)
            assert exc.value.status_code == 404

        stored = await fb_session.scalar(
            select(Feedback).where(Feedback.message_id == message_id)
        )
        assert stored.score == 1
        assert stored.thread_id == str(mine.id)

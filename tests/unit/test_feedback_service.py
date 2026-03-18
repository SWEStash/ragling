"""
Unit tests for rag_api/services/feedback.py.

Covers:
- get_observability_backend factory
- NullBackend behaviour (log, return None)
- LangfuseBackend.post_score (delegates to Langfuse client, flushes, returns key)
- post_observability_score async task (DB update, skip when None, exception swallowed)
"""

import logging
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_settings_with_langfuse():
    from rag_api.config import Settings

    return Settings(
        AI_SERVICE_API_KEY="k",
        AI_SERVICE_ENDPOINT="https://test.openai.azure.com/",
        AI_SERVICE_CHAT_DEPLOYMENT_NAME="gpt-4o-mini",
        AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME="text-embedding-3-small",
        CMS_URL="http://localhost:1400",
        CMS_API_TOKEN="tok",
        LANGFUSE_PUBLIC_KEY="pub",
        LANGFUSE_SECRET_KEY="sec",
        LANGFUSE_HOST="http://lf:3000",
    )


def _make_settings_without_langfuse(**missing):
    kwargs = dict(
        AI_SERVICE_API_KEY="k",
        AI_SERVICE_ENDPOINT="https://test.openai.azure.com/",
        AI_SERVICE_CHAT_DEPLOYMENT_NAME="gpt-4o-mini",
        AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME="text-embedding-3-small",
        CMS_URL="http://localhost:1400",
        CMS_API_TOKEN="tok",
        LANGFUSE_PUBLIC_KEY="pub",
        LANGFUSE_SECRET_KEY="sec",
        LANGFUSE_HOST="http://lf:3000",
    )
    for key in missing:
        kwargs.pop(key, None)
        kwargs[key] = None
    from rag_api.config import Settings

    return Settings(**kwargs)


# ---------------------------------------------------------------------------
# TestGetObservabilityBackend
# ---------------------------------------------------------------------------


class TestGetObservabilityBackend:
    def test_returns_langfuse_backend_when_all_keys_set(self):
        from rag_api.services.feedback import LangfuseBackend, get_observability_backend

        settings = _make_settings_with_langfuse()
        with patch("langfuse.Langfuse"):
            backend = get_observability_backend(settings)
        assert isinstance(backend, LangfuseBackend)

    def test_returns_null_backend_when_public_key_missing(self):
        from rag_api.services.feedback import NullBackend, get_observability_backend

        settings = _make_settings_without_langfuse(LANGFUSE_PUBLIC_KEY=None)
        backend = get_observability_backend(settings)
        assert isinstance(backend, NullBackend)

    def test_returns_null_backend_when_secret_key_missing(self):
        from rag_api.services.feedback import NullBackend, get_observability_backend

        settings = _make_settings_without_langfuse(LANGFUSE_SECRET_KEY=None)
        backend = get_observability_backend(settings)
        assert isinstance(backend, NullBackend)

    def test_returns_null_backend_when_host_missing(self):
        from rag_api.services.feedback import NullBackend, get_observability_backend

        settings = _make_settings_without_langfuse(LANGFUSE_HOST=None)
        backend = get_observability_backend(settings)
        assert isinstance(backend, NullBackend)

    def test_conforms_to_protocol(self):
        from rag_api.services.feedback import (
            LangfuseBackend,
            NullBackend,
            ObservabilityBackend,
            get_observability_backend,
        )

        null = NullBackend()
        assert isinstance(null, ObservabilityBackend)

        settings = _make_settings_with_langfuse()
        with patch("langfuse.Langfuse"):
            lf = get_observability_backend(settings)
        assert isinstance(lf, ObservabilityBackend)


# ---------------------------------------------------------------------------
# TestNullBackend
# ---------------------------------------------------------------------------


class TestNullBackend:
    def test_post_score_returns_none(self):
        from rag_api.services.feedback import NullBackend

        result = NullBackend().post_score("trace-1", 1, None, "key-1")
        assert result is None

    def test_post_score_does_not_raise(self):
        from rag_api.services.feedback import NullBackend

        NullBackend().post_score("trace-x", 0, "any comment", "idem-key")

    def test_post_score_emits_debug_log(self, caplog):
        from rag_api.services.feedback import NullBackend

        with caplog.at_level(logging.DEBUG, logger="rag_api.services.feedback"):
            NullBackend().post_score("trace-debug", 1, None, "key")
        assert any("trace-debug" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# TestLangfuseBackend
# ---------------------------------------------------------------------------


class TestLangfuseBackend:
    def _make_backend(self):
        from rag_api.services.feedback import LangfuseBackend

        mock_lf = MagicMock()
        settings = _make_settings_with_langfuse()
        with patch("langfuse.Langfuse", return_value=mock_lf):
            backend = LangfuseBackend(settings)
        backend._lf = mock_lf
        return backend, mock_lf

    def test_post_score_calls_lf_score_with_correct_args(self):
        backend, mock_lf = self._make_backend()
        trace_id = "trace-lf-1"
        idempotency_key = str(uuid4())

        backend.post_score(trace_id, 1, "great", idempotency_key)

        mock_lf.create_score.assert_called_once_with(
            trace_id=trace_id,
            name="user-feedback",
            value=1.0,
            comment="great",
            score_id=idempotency_key,
        )

    def test_post_score_calls_flush(self):
        backend, mock_lf = self._make_backend()
        backend.post_score("trace-2", 0, None, "key-2")
        mock_lf.flush.assert_called_once()

    def test_post_score_returns_idempotency_key(self):
        backend, _ = self._make_backend()
        key = str(uuid4())
        result = backend.post_score("trace-3", 1, None, key)
        assert result == key


# ---------------------------------------------------------------------------
# TestPostObservabilityScore
# ---------------------------------------------------------------------------


class TestPostObservabilityScore:
    async def test_updates_ext_score_id_when_backend_returns_id(self):
        from rag_api.services.feedback import post_observability_score

        feedback_id = uuid4()
        ext_id = str(uuid4())

        mock_backend = MagicMock()
        mock_backend.post_score.return_value = ext_id

        mock_row = MagicMock()
        mock_session = AsyncMock()
        mock_session.get = AsyncMock(return_value=mock_row)
        mock_session.commit = AsyncMock()
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "rag_api.services.feedback.get_observability_backend",
                return_value=mock_backend,
            ),
            patch("rag_api.services.feedback.get_settings"),
            patch("rag_api.services.feedback.AsyncSessionDB", return_value=mock_cm),
        ):
            await post_observability_score(feedback_id, "trace-upd", 1, None)

        assert mock_row.ext_score_id == ext_id
        mock_session.commit.assert_called_once()

    async def test_skips_db_update_when_backend_returns_none(self):
        from rag_api.services.feedback import post_observability_score

        feedback_id = uuid4()
        mock_backend = MagicMock()
        mock_backend.post_score.return_value = None

        mock_session = AsyncMock()
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "rag_api.services.feedback.get_observability_backend",
                return_value=mock_backend,
            ),
            patch("rag_api.services.feedback.get_settings"),
            patch("rag_api.services.feedback.AsyncSessionDB", return_value=mock_cm),
        ):
            await post_observability_score(feedback_id, "trace-null", 0, None)

        mock_session.get.assert_not_called()
        mock_session.commit.assert_not_called()

    async def test_skips_update_when_feedback_row_missing(self):
        from rag_api.services.feedback import post_observability_score

        feedback_id = uuid4()
        ext_id = str(uuid4())
        mock_backend = MagicMock()
        mock_backend.post_score.return_value = ext_id

        mock_session = AsyncMock()
        mock_session.get = AsyncMock(return_value=None)
        mock_session.commit = AsyncMock()
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "rag_api.services.feedback.get_observability_backend",
                return_value=mock_backend,
            ),
            patch("rag_api.services.feedback.get_settings"),
            patch("rag_api.services.feedback.AsyncSessionDB", return_value=mock_cm),
        ):
            await post_observability_score(feedback_id, "trace-missing", 1, None)

        mock_session.commit.assert_not_called()

    async def test_exception_is_logged_not_raised(self, caplog):
        from rag_api.services.feedback import post_observability_score

        feedback_id = uuid4()
        mock_backend = MagicMock()
        mock_backend.post_score.side_effect = RuntimeError("backend down")

        with (
            patch(
                "rag_api.services.feedback.get_observability_backend",
                return_value=mock_backend,
            ),
            patch("rag_api.services.feedback.get_settings"),
            caplog.at_level(logging.ERROR, logger="rag_api.services.feedback"),
        ):
            await post_observability_score(feedback_id, "trace-err", 1, None)

        assert any("Failed to post score" in r.message for r in caplog.records)

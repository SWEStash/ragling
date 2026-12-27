"""Unit tests for RateLimiterService and the FastAPI rate-limit dependencies."""

import hashlib
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# RateLimiterService — pure service tests (no FastAPI)
# ---------------------------------------------------------------------------


@pytest.fixture
def llm_limiter():
    """RateLimiter configured with a very tight LLM tier (2/minute, 5/day)."""
    from rag_api.services.rate_limit import RateLimiterService

    return RateLimiterService(
        storage_uri="memory://",
        limits_config={
            "llm": ["2/minute", "5/day"],
            "m2m": ["10/minute"],
        },
    )


class TestRateLimiterService:
    def test_allows_requests_under_limit(self, llm_limiter):
        for _ in range(2):
            llm_limiter.check("llm", "user-a")

    def test_blocks_on_exceeded_limit(self, llm_limiter):
        llm_limiter.check("llm", "user-b")
        llm_limiter.check("llm", "user-b")
        with pytest.raises(HTTPException) as exc_info:
            llm_limiter.check("llm", "user-b")
        assert exc_info.value.status_code == 429

    def test_retry_after_header_present(self, llm_limiter):
        llm_limiter.check("llm", "user-c")
        llm_limiter.check("llm", "user-c")
        with pytest.raises(HTTPException) as exc_info:
            llm_limiter.check("llm", "user-c")
        assert "Retry-After" in exc_info.value.headers
        assert int(exc_info.value.headers["Retry-After"]) >= 1

    def test_independent_keys(self, llm_limiter):
        # Exhaust limit for user-d but not user-e
        llm_limiter.check("llm", "user-d")
        llm_limiter.check("llm", "user-d")
        with pytest.raises(HTTPException):
            llm_limiter.check("llm", "user-d")
        # user-e still has capacity
        llm_limiter.check("llm", "user-e")

    def test_multiple_limits_all_checked(self):
        """Per-minute limit is exhausted before per-day; 429 fires on the minute limit."""
        from rag_api.services.rate_limit import RateLimiterService

        # 1/minute, 100/day — minute limit is the binding constraint
        limiter = RateLimiterService(
            storage_uri="memory://",
            limits_config={"llm": ["1/minute", "100/day"]},
        )
        limiter.check("llm", "user-f")  # allowed
        with pytest.raises(HTTPException) as exc_info:
            limiter.check("llm", "user-f")  # minute limit hit
        assert exc_info.value.status_code == 429

    def test_unknown_tier_raises_value_error(self, llm_limiter):
        with pytest.raises(ValueError, match="Unknown rate limit tier"):
            llm_limiter.check("nonexistent", "some-key")

    def test_empty_limits_config_raises(self):
        from rag_api.services.rate_limit import RateLimiterService

        with pytest.raises(ValueError, match="at least one tier"):
            RateLimiterService(storage_uri="memory://", limits_config={})

    def test_m2m_tier_independent_from_llm(self, llm_limiter):
        """M2M and LLM tiers do not share counters."""
        llm_limiter.check("m2m", "key-hash-1")
        llm_limiter.check("m2m", "key-hash-1")
        # LLM counter for user-g is still at 0
        llm_limiter.check("llm", "user-g")


# ---------------------------------------------------------------------------
# check_llm_rate_limit dependency — behaviour tests
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_user():
    user = MagicMock()
    user.id = "user-uuid-123"
    return user


@pytest.fixture
def mock_limiter():
    return MagicMock()


class TestCheckLlmRateLimit:
    @pytest.mark.asyncio
    async def test_calls_check_with_user_id(
        self, mock_user, mock_limiter, fake_settings
    ):
        from rag_api.dependencies import check_llm_rate_limit

        settings = fake_settings(RATE_LIMIT_ENABLED=True, OVERRIDE_AUTH_DISABLED=None)
        await check_llm_rate_limit(
            current_user=mock_user,
            limiter=mock_limiter,
            settings=settings,
        )
        mock_limiter.check.assert_called_once_with("llm", str(mock_user.id))

    @pytest.mark.asyncio
    async def test_skips_when_auth_disabled(
        self, mock_user, mock_limiter, fake_settings
    ):
        from rag_api.dependencies import check_llm_rate_limit

        settings = fake_settings(RATE_LIMIT_ENABLED=True, OVERRIDE_AUTH_DISABLED=True)
        await check_llm_rate_limit(
            current_user=mock_user,
            limiter=mock_limiter,
            settings=settings,
        )
        mock_limiter.check.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_rate_limit_disabled(
        self, mock_user, mock_limiter, fake_settings
    ):
        from rag_api.dependencies import check_llm_rate_limit

        settings = fake_settings(RATE_LIMIT_ENABLED=False, OVERRIDE_AUTH_DISABLED=None)
        await check_llm_rate_limit(
            current_user=mock_user,
            limiter=mock_limiter,
            settings=settings,
        )
        mock_limiter.check.assert_not_called()

    @pytest.mark.asyncio
    async def test_propagates_429(self, mock_user, mock_limiter, fake_settings):
        from rag_api.dependencies import check_llm_rate_limit

        mock_limiter.check.side_effect = HTTPException(
            status_code=429, detail="Rate limit exceeded"
        )
        settings = fake_settings(RATE_LIMIT_ENABLED=True, OVERRIDE_AUTH_DISABLED=None)
        with pytest.raises(HTTPException) as exc_info:
            await check_llm_rate_limit(
                current_user=mock_user,
                limiter=mock_limiter,
                settings=settings,
            )
        assert exc_info.value.status_code == 429


# ---------------------------------------------------------------------------
# check_m2m_rate_limit dependency — behaviour tests
# ---------------------------------------------------------------------------


class TestCheckM2mRateLimit:
    @pytest.mark.asyncio
    async def test_uses_hashed_key(self, mock_limiter, fake_settings):
        from rag_api.dependencies import check_m2m_rate_limit, require_content_access

        raw_key = "my-secret-api-key"
        expected_hash = hashlib.sha256(raw_key.encode()).hexdigest()[:16]

        request = MagicMock()
        request.headers = {"X-API-Key": raw_key}
        settings = fake_settings(
            RATE_LIMIT_ENABLED=True, OVERRIDE_AUTH_DISABLED=None, M2M_API_KEYS=raw_key
        )

        await require_content_access(request, settings)
        await check_m2m_rate_limit(
            request=request,
            limiter=mock_limiter,
            settings=settings,
        )
        mock_limiter.check.assert_called_once_with("m2m", expected_hash)

    @pytest.mark.asyncio
    async def test_key_is_not_raw(self, mock_limiter, fake_settings):
        """Raw API key must never appear in the counter storage key."""
        from rag_api.dependencies import check_m2m_rate_limit, require_content_access

        raw_key = "super-secret"
        request = MagicMock()
        request.headers = {"X-API-Key": raw_key}
        settings = fake_settings(
            RATE_LIMIT_ENABLED=True, OVERRIDE_AUTH_DISABLED=None, M2M_API_KEYS=raw_key
        )

        await require_content_access(request, settings)
        await check_m2m_rate_limit(
            request=request,
            limiter=mock_limiter,
            settings=settings,
        )
        used_key = mock_limiter.check.call_args[0][1]
        assert raw_key not in used_key
        assert len(used_key) == 16

    @pytest.mark.asyncio
    async def test_skips_when_auth_disabled(self, mock_limiter, fake_settings):
        from rag_api.dependencies import check_m2m_rate_limit

        request = MagicMock()
        request.headers = {"X-API-Key": "any-key"}
        settings = fake_settings(RATE_LIMIT_ENABLED=True, OVERRIDE_AUTH_DISABLED=True)

        await check_m2m_rate_limit(
            request=request,
            limiter=mock_limiter,
            settings=settings,
        )
        mock_limiter.check.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_rate_limit_disabled(self, mock_limiter, fake_settings):
        from rag_api.dependencies import check_m2m_rate_limit

        request = MagicMock()
        request.headers = {"X-API-Key": "any-key"}
        settings = fake_settings(RATE_LIMIT_ENABLED=False, OVERRIDE_AUTH_DISABLED=None)

        await check_m2m_rate_limit(
            request=request,
            limiter=mock_limiter,
            settings=settings,
        )
        mock_limiter.check.assert_not_called()

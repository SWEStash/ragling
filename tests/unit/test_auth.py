"""
Unit tests for authentication helpers and dependencies.

Tests cover:
- validate_cms_token: valid token, 401/403, network errors, caching
- get_current_user: missing header, malformed header, AUTH_DISABLED bypass,
  valid token → user creation, valid token → existing user returned
- validate_api_key: key present/absent in allowed list
- require_api_key: dependency raises 401/500 or passes; AUTH_DISABLED bypass
"""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════════════════════
# 1. validate_cms_token
# ═══════════════════════════════════════════════════════════════════════════


class TestValidateCmsToken:
    """Tests for rag_api.services.auth.validate_cms_token."""

    @pytest.fixture(autouse=True)
    def clear_cache(self):
        """Reset the TTL cache before each test to prevent cross-test pollution."""
        from rag_api.services import auth as auth_module

        auth_module._cache.clear()

    @pytest.fixture
    def mock_settings(self, settings):
        return settings

    async def test_valid_token_returns_user_dict(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        cms_user = {"id": 42, "username": "testuser", "email": "test@example.com"}
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.is_success = True
        mock_response.json.return_value = cms_user

        with patch("httpx.AsyncClient.get", AsyncMock(return_value=mock_response)):
            result = await validate_cms_token("valid-token", mock_settings)

        assert result == cms_user

    async def test_valid_token_is_cached(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        cms_user = {"id": 1, "username": "cached"}
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.is_success = True
        mock_response.json.return_value = cms_user

        mock_get = AsyncMock(return_value=mock_response)
        with patch("httpx.AsyncClient.get", mock_get):
            await validate_cms_token("cached-token", mock_settings)
            await validate_cms_token("cached-token", mock_settings)

        # Should only call CMS once — second call hits cache
        mock_get.assert_called_once()

    async def test_401_raises_http_401(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.is_success = False

        with patch("httpx.AsyncClient.get", AsyncMock(return_value=mock_response)):
            with pytest.raises(HTTPException) as exc_info:
                await validate_cms_token("expired-token", mock_settings)

        assert exc_info.value.status_code == 401
        assert (
            "invalid" in exc_info.value.detail.lower()
            or "expired" in exc_info.value.detail.lower()
        )

    async def test_403_raises_http_401(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.is_success = False

        with patch("httpx.AsyncClient.get", AsyncMock(return_value=mock_response)):
            with pytest.raises(HTTPException) as exc_info:
                await validate_cms_token("forbidden-token", mock_settings)

        assert exc_info.value.status_code == 401

    async def test_network_error_raises_503(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        with patch(
            "httpx.AsyncClient.get",
            AsyncMock(side_effect=httpx.ConnectError("Connection refused")),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await validate_cms_token("any-token", mock_settings)

        assert exc_info.value.status_code == 503

    async def test_timeout_raises_503(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        with patch(
            "httpx.AsyncClient.get",
            AsyncMock(side_effect=httpx.TimeoutException("timed out")),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await validate_cms_token("any-token", mock_settings)

        assert exc_info.value.status_code == 503

    async def test_cms_server_error_raises_503(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.is_success = False

        with patch("httpx.AsyncClient.get", AsyncMock(return_value=mock_response)):
            with pytest.raises(HTTPException) as exc_info:
                await validate_cms_token("any-token", mock_settings)

        assert exc_info.value.status_code == 503

    async def test_different_tokens_cached_separately(self, mock_settings):
        from rag_api.services.auth import validate_cms_token

        def _make_response(user_id):
            r = MagicMock()
            r.status_code = 200
            r.is_success = True
            r.json.return_value = {"id": user_id}
            return r

        with patch(
            "httpx.AsyncClient.get",
            AsyncMock(
                side_effect=[
                    _make_response(1),
                    _make_response(2),
                ]
            ),
        ):
            result_a = await validate_cms_token("token-a", mock_settings)
            result_b = await validate_cms_token("token-b", mock_settings)

        assert result_a["id"] == 1
        assert result_b["id"] == 2


# ═══════════════════════════════════════════════════════════════════════════
# 2. get_current_user dependency
# ═══════════════════════════════════════════════════════════════════════════


class TestGetCurrentUser:
    """Tests for rag_api.dependencies.get_current_user."""

    def _make_request(self, authorization: str | None = None) -> MagicMock:
        request = MagicMock()
        headers = {}
        if authorization is not None:
            headers["Authorization"] = authorization
        request.headers = headers
        return request

    def _make_db(self, existing_user=None) -> AsyncMock:
        """Return a mock AsyncSession that yields existing_user on execute."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none = MagicMock(return_value=existing_user)

        db = AsyncMock()
        db.execute = AsyncMock(return_value=mock_result)
        db.add = MagicMock()
        db.commit = AsyncMock()
        db.refresh = AsyncMock()
        return db

    def _make_settings(self, auth_disabled: bool = False) -> MagicMock:
        s = MagicMock()
        s.AUTH_DISABLED = auth_disabled
        s.CMS_URL = "http://localhost:1400"
        return s

    async def test_missing_authorization_header_raises_401(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization=None)
        db = self._make_db()
        settings = self._make_settings()

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_malformed_header_no_bearer_raises_401(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization="Token abc123")
        db = self._make_db()
        settings = self._make_settings()

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_auth_disabled_returns_dev_user(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        dev_user = MagicMock(spec=User)
        dev_user.external_id = "dev-user"

        request = self._make_request(authorization="Bearer any-token")
        db = self._make_db(existing_user=dev_user)
        settings = self._make_settings(auth_disabled=True)

        result = await get_current_user(request=request, db=db, settings=settings)

        assert result.external_id == "dev-user"
        # validate_cms_token should NOT have been called
        db.execute.assert_called_once()  # SELECT only, no CMS call

    async def test_auth_disabled_creates_dev_user_if_missing(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization="Bearer any-token")
        db = self._make_db(existing_user=None)
        settings = self._make_settings(auth_disabled=True)

        # When user doesn't exist, refresh sets external_id
        async def _refresh(user):
            user.external_id = "dev-user"

        db.refresh = AsyncMock(side_effect=_refresh)

        result = await get_current_user(request=request, db=db, settings=settings)

        db.add.assert_called_once()
        db.commit.assert_called_once()
        db.refresh.assert_called_once()

    async def test_valid_token_returns_existing_user(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        existing_user = MagicMock(spec=User)
        existing_user.external_id = "42"

        request = self._make_request(authorization="Bearer valid-jwt")
        db = self._make_db(existing_user=existing_user)
        settings = self._make_settings(auth_disabled=False)

        cms_data = {"id": 42, "username": "user42"}
        with patch(
            "rag_api.dependencies.validate_cms_token",
            AsyncMock(return_value=cms_data),
        ):
            result = await get_current_user(request=request, db=db, settings=settings)

        assert result.external_id == "42"
        db.add.assert_not_called()  # user already exists — no insert

    async def test_valid_token_creates_new_user(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization="Bearer new-user-jwt")
        db = self._make_db(existing_user=None)
        settings = self._make_settings(auth_disabled=False)

        cms_data = {"id": 99, "username": "newuser"}
        with patch(
            "rag_api.dependencies.validate_cms_token",
            AsyncMock(return_value=cms_data),
        ):
            await get_current_user(request=request, db=db, settings=settings)

        db.add.assert_called_once()
        db.commit.assert_called_once()
        db.refresh.assert_called_once()

    async def test_invalid_token_propagates_401(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization="Bearer bad-token")
        db = self._make_db()
        settings = self._make_settings(auth_disabled=False)

        with patch(
            "rag_api.dependencies.validate_cms_token",
            AsyncMock(
                side_effect=HTTPException(
                    status_code=401, detail="Token invalid or expired"
                )
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_cms_unavailable_propagates_503(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization="Bearer some-token")
        db = self._make_db()
        settings = self._make_settings(auth_disabled=False)

        with patch(
            "rag_api.dependencies.validate_cms_token",
            AsyncMock(
                side_effect=HTTPException(
                    status_code=503, detail="Authentication service not available"
                )
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 503


# ═══════════════════════════════════════════════════════════════════════════
# 3. validate_api_key
# ═══════════════════════════════════════════════════════════════════════════


class TestValidateApiKey:
    """Tests for rag_api.services.auth.validate_api_key."""

    def test_key_present_in_single_element_list(self):
        from rag_api.services.auth import validate_api_key

        assert validate_api_key("secret", ["secret"]) is True

    def test_key_present_in_multi_element_list(self):
        from rag_api.services.auth import validate_api_key

        assert validate_api_key("key-b", ["key-a", "key-b", "key-c"]) is True

    def test_key_absent_returns_false(self):
        from rag_api.services.auth import validate_api_key

        assert validate_api_key("wrong", ["key-a", "key-b"]) is False

    def test_empty_list_returns_false(self):
        from rag_api.services.auth import validate_api_key

        assert validate_api_key("any-key", []) is False

    def test_partial_key_does_not_match(self):
        from rag_api.services.auth import validate_api_key

        assert validate_api_key("secret-ke", ["secret-key"]) is False

    def test_key_with_extra_suffix_does_not_match(self):
        from rag_api.services.auth import validate_api_key

        assert validate_api_key("secret-key-extra", ["secret-key"]) is False


# ═══════════════════════════════════════════════════════════════════════════
# 4. require_api_key dependency
# ═══════════════════════════════════════════════════════════════════════════


class TestRequireApiKey:
    """Tests for rag_api.dependencies.require_api_key."""

    def _make_settings(
        self, auth_disabled: bool = False, m2m_api_keys=None
    ) -> MagicMock:
        s = MagicMock()
        s.AUTH_DISABLED = auth_disabled
        s.M2M_API_KEYS = m2m_api_keys
        return s

    def _make_request(self, api_key=None) -> MagicMock:
        request = MagicMock()
        headers = {}
        if api_key is not None:
            headers["X-API-Key"] = api_key
        request.headers = headers
        return request

    async def test_valid_key_passes(self):
        from rag_api.dependencies import require_api_key

        request = self._make_request(api_key="valid-key")
        settings = self._make_settings(m2m_api_keys="valid-key")

        await require_api_key(request=request, settings=settings)  # no exception

    async def test_key_matched_among_multiple(self):
        from rag_api.dependencies import require_api_key

        request = self._make_request(api_key="key-2")
        settings = self._make_settings(m2m_api_keys="key-1,key-2,key-3")

        await require_api_key(request=request, settings=settings)  # no exception

    async def test_missing_header_raises_401(self):
        from rag_api.dependencies import require_api_key

        request = self._make_request(api_key=None)
        settings = self._make_settings(m2m_api_keys="some-key")

        with pytest.raises(HTTPException) as exc_info:
            await require_api_key(request=request, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_invalid_key_raises_401(self):
        from rag_api.dependencies import require_api_key

        request = self._make_request(api_key="wrong-key")
        settings = self._make_settings(m2m_api_keys="correct-key")

        with pytest.raises(HTTPException) as exc_info:
            await require_api_key(request=request, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_missing_config_raises_500(self):
        from rag_api.dependencies import require_api_key

        request = self._make_request(api_key="any-key")
        settings = self._make_settings(m2m_api_keys=None)

        with pytest.raises(HTTPException) as exc_info:
            await require_api_key(request=request, settings=settings)

        assert exc_info.value.status_code == 500

    async def test_auth_disabled_bypasses_all_checks(self):
        from rag_api.dependencies import require_api_key

        # No key and no config — would fail if checks ran
        request = self._make_request(api_key=None)
        settings = self._make_settings(auth_disabled=True, m2m_api_keys=None)

        await require_api_key(request=request, settings=settings)  # no exception

    async def test_keys_with_whitespace_still_match(self):
        from rag_api.dependencies import require_api_key

        # Config may have spaces around commas — they must be stripped
        request = self._make_request(api_key="my-key")
        settings = self._make_settings(m2m_api_keys=" my-key , other-key ")

        await require_api_key(request=request, settings=settings)  # no exception

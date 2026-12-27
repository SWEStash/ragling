"""
Unit tests for authentication helpers and dependencies.

Tests cover:
- Tokens signed with the shared secret
- get_current_user: missing header, malformed header, AUTH_DISABLED bypass,
  valid JWT → user creation, valid JWT → existing user returned,
  X-Service-Key path (valid, missing X-User-Id, invalid key, unconfigured)
- validate_api_key: key present/absent in allowed list
- require_content_access: dependency raises 401/500 or passes; AUTH_DISABLED bypass
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════════════════════
# 1. Shared secret tokens
# ═══════════════════════════════════════════════════════════════════════════


class TestSharedSecret:
    """Tokens signed with ASSISTANT_JWT_SECRET. Selection is in test_auth_providers."""

    _SECRET = "test-secret-key-with-enough-length-32b"

    async def _verify(self, payload: dict, secret: str = _SECRET):
        from rag_api.auth.shared_secret import SPEC

        settings = MagicMock(ASSISTANT_JWT_SECRET=self._SECRET)
        return await SPEC.build(settings)(jwt.encode(payload, secret, "HS256"))

    async def test_valid_token(self):
        exp = datetime.now(UTC) + timedelta(hours=1)
        identity = await self._verify({"sub": "42", "name": "Ada", "exp": exp})
        assert (identity.user_id, identity.name) == ("42", "Ada")

    async def test_bad_tokens_are_refused(self):
        from rag_api.auth import InvalidToken

        later = datetime.now(UTC) + timedelta(hours=1)
        earlier = datetime.now(UTC) - timedelta(hours=1)
        for payload in (
            {"sub": "42", "exp": earlier},
            {"sub": "42"},
            {"exp": later},
        ):
            with pytest.raises(InvalidToken):
                await self._verify(payload)
        with pytest.raises(InvalidToken):
            await self._verify({"sub": "42", "exp": later}, secret="another" * 6)


# ═══════════════════════════════════════════════════════════════════════════
# 2. get_current_user dependency
# ═══════════════════════════════════════════════════════════════════════════


class TestGetCurrentUser:
    """Tests for rag_api.dependencies.get_current_user."""

    def _make_request(
        self,
        authorization: str | None = None,
        service_key: str | None = None,
        user_id: str | None = None,
        authenticate: AsyncMock | None = None,
    ) -> MagicMock:
        request = MagicMock()
        request.app.state.authenticate = authenticate
        headers = {}
        if authorization is not None:
            headers["Authorization"] = authorization
        if service_key is not None:
            headers["X-Service-Key"] = service_key
        if user_id is not None:
            headers["X-User-Id"] = user_id
        request.headers = headers
        return request

    def _make_db(self, existing_user=None) -> AsyncMock:
        mock_result = MagicMock()
        mock_result.scalar_one_or_none = MagicMock(return_value=existing_user)
        db = AsyncMock()
        db.execute = AsyncMock(return_value=mock_result)
        db.add = MagicMock()
        db.commit = AsyncMock()
        db.refresh = AsyncMock()
        return db

    def _make_settings(
        self,
        auth_disabled: bool = False,
        jwt_secret: str | None = "test-secret",
        service_service_key: str | None = None,
    ) -> MagicMock:
        s = MagicMock()
        s.AUTH_DISABLED = auth_disabled
        s.ASSISTANT_JWT_SECRET = jwt_secret
        s.TRUSTED_SERVICE_KEY = service_service_key
        return s

    # --- AUTH_DISABLED bypass ---

    async def test_auth_disabled_returns_dev_user(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        dev_user = MagicMock(spec=User)
        dev_user.external_id = "dev-user"

        request = self._make_request()
        db = self._make_db(existing_user=dev_user)
        settings = self._make_settings(auth_disabled=True)

        result = await get_current_user(request=request, db=db, settings=settings)

        assert result.external_id == "dev-user"
        db.execute.assert_called_once()  # SELECT only

    async def test_auth_disabled_creates_dev_user_if_missing(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request()
        db = self._make_db(existing_user=None)
        settings = self._make_settings(auth_disabled=True)

        async def _refresh(user):
            user.external_id = "dev-user"

        db.refresh = AsyncMock(side_effect=_refresh)

        await get_current_user(request=request, db=db, settings=settings)

        db.add.assert_called_once()
        db.commit.assert_called_once()
        db.refresh.assert_called_once()

    # --- Bearer JWT path ---

    async def test_missing_authorization_header_raises_401(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request()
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

    async def test_valid_token_returns_existing_user(self):
        from rag_api.auth import Identity
        from rag_api.dependencies import get_current_user

        identity = Identity(user_id="42", name="Ada")
        authenticate = AsyncMock(return_value=identity)
        request = self._make_request("Bearer token", authenticate=authenticate)
        existing = MagicMock(external_id="42")
        db = self._make_db(existing_user=existing)

        user = await get_current_user(request, db, self._make_settings())

        assert user is existing
        assert request.state.identity is identity
        authenticate.assert_awaited_once_with("token")
        db.add.assert_not_called()

    async def test_valid_token_creates_new_user(self):
        from rag_api.auth import Identity
        from rag_api.dependencies import get_current_user

        authenticate = AsyncMock(return_value=Identity(user_id="99"))
        request = self._make_request("bearer token", authenticate=authenticate)
        db = self._make_db(existing_user=None)

        await get_current_user(request, db, self._make_settings())

        assert db.add.call_args.args[0].external_id == "99"
        db.commit.assert_called_once()

    async def test_two_first_requests_at_once_share_the_user(self):
        from sqlalchemy.exc import IntegrityError

        from rag_api.auth import Identity
        from rag_api.dependencies import get_current_user

        authenticate = AsyncMock(return_value=Identity(user_id="99"))
        request = self._make_request("Bearer token", authenticate=authenticate)
        winner = MagicMock(external_id="99")
        db = self._make_db()
        db.execute.return_value.scalar_one_or_none.side_effect = [None, winner]
        db.execute.return_value.scalar_one.return_value = winner
        db.commit.side_effect = IntegrityError("insert", {}, Exception("duplicate"))

        assert await get_current_user(request, db, self._make_settings()) is winner
        db.rollback.assert_awaited_once()

    @pytest.mark.parametrize("user_id", ["", "x" * 256, None])
    async def test_unusable_user_id_is_refused(self, user_id):
        """Plugins decide the id, so its limits are checked here."""
        from rag_api.auth import Identity
        from rag_api.dependencies import get_current_user

        authenticate = AsyncMock(return_value=Identity(user_id=user_id))
        request = self._make_request("Bearer token", authenticate=authenticate)
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request, self._make_db(), self._make_settings())
        assert exc_info.value.status_code == 401

    @pytest.mark.parametrize(
        "error, expected", [("InvalidToken", 401), ("AuthUnavailable", 503)]
    )
    async def test_failures_become_responses(self, error, expected):
        from rag_api import auth
        from rag_api.dependencies import get_current_user

        authenticate = AsyncMock(side_effect=getattr(auth, error)("internal detail"))
        request = self._make_request("Bearer token", authenticate=authenticate)
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request, self._make_db(), self._make_settings())
        assert exc_info.value.status_code == expected
        assert "internal detail" not in str(exc_info.value.detail)

    # --- X-Service-Key (Trusted service) path ---

    async def test_service_key_valid_returns_user(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        existing_user = MagicMock(spec=User)
        existing_user.external_id = "42"

        request = self._make_request(service_key="my-service-key", user_id="42")
        db = self._make_db(existing_user=existing_user)
        settings = self._make_settings(service_service_key="my-service-key")

        result = await get_current_user(request=request, db=db, settings=settings)

        assert result.external_id == "42"

    async def test_service_key_user_id_too_long_raises_400(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(service_key="my-service-key", user_id="x" * 256)
        settings = self._make_settings(service_service_key="my-service-key")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                request=request, db=self._make_db(), settings=settings
            )

        assert exc_info.value.status_code == 400

    async def test_service_key_accepts_non_numeric_user_id(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        existing_user = MagicMock(spec=User)
        request = self._make_request(service_key="my-service-key", user_id="user-7f3a")
        settings = self._make_settings(service_service_key="my-service-key")

        result = await get_current_user(
            request=request, db=self._make_db(existing_user), settings=settings
        )

        assert result is existing_user

    async def test_service_key_missing_user_id_raises_400(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(service_key="my-service-key")  # no X-User-Id
        db = self._make_db()
        settings = self._make_settings(service_service_key="my-service-key")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 400

    async def test_invalid_service_key_raises_401(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(service_key="wrong-key", user_id="user-1")
        db = self._make_db()
        settings = self._make_settings(service_service_key="correct-key")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_unconfigured_trusted_service_service_key_raises_500(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(service_key="some-key", user_id="user-1")
        db = self._make_db()
        settings = self._make_settings(service_service_key=None)

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 500

    # --- X-User-Id range validation ---

    async def test_service_key_user_id_minimum_valid_passes(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        existing_user = MagicMock(spec=User)
        existing_user.external_id = "1"

        request = self._make_request(service_key="my-service-key", user_id="1")
        db = self._make_db(existing_user=existing_user)
        settings = self._make_settings(service_service_key="my-service-key")

        result = await get_current_user(request=request, db=db, settings=settings)

        assert result.external_id == "1"


# ═══════════════════════════════════════════════════════════════════════════
# 3. validate_api_key
# ═══════════════════════════════════════════════════════════════════════════


class TestValidateApiKey:
    """Tests for rag_api.auth.keys.validate_api_key."""

    def test_key_present_in_single_element_list(self):
        from rag_api.auth.keys import validate_api_key

        assert validate_api_key("secret", ["secret"]) is True

    def test_key_present_in_multi_element_list(self):
        from rag_api.auth.keys import validate_api_key

        assert validate_api_key("key-b", ["key-a", "key-b", "key-c"]) is True

    def test_key_absent_returns_false(self):
        from rag_api.auth.keys import validate_api_key

        assert validate_api_key("wrong", ["key-a", "key-b"]) is False

    def test_non_ascii_key_returns_false(self):
        from rag_api.auth.keys import validate_api_key

        assert validate_api_key("clé", ["key"]) is False

    def test_empty_list_returns_false(self):
        from rag_api.auth.keys import validate_api_key

        assert validate_api_key("any-key", []) is False

    def test_partial_key_does_not_match(self):
        from rag_api.auth.keys import validate_api_key

        assert validate_api_key("secret-ke", ["secret-key"]) is False

    def test_key_with_extra_suffix_does_not_match(self):
        from rag_api.auth.keys import validate_api_key

        assert validate_api_key("secret-key-extra", ["secret-key"]) is False


# ═══════════════════════════════════════════════════════════════════════════
# 4. require_content_access dependency
# ═══════════════════════════════════════════════════════════════════════════


class TestRequireContentAccess:
    """Tests for rag_api.dependencies.require_content_access."""

    def _make_settings(
        self, auth_disabled: bool = False, m2m_api_keys=None, content_scope=None
    ) -> MagicMock:
        s = MagicMock()
        s.AUTH_DISABLED = auth_disabled
        s.M2M_API_KEYS = m2m_api_keys
        s.AUTH_CONTENT_SCOPE = content_scope
        return s

    def _make_request(self, api_key=None) -> MagicMock:
        request = MagicMock()
        headers = {}
        if api_key is not None:
            headers["X-API-Key"] = api_key
        request.headers = headers
        return request

    async def test_valid_key_passes(self):
        from rag_api.dependencies import require_content_access

        request = self._make_request(api_key="valid-key")
        settings = self._make_settings(m2m_api_keys="valid-key")

        await require_content_access(request=request, settings=settings)  # no exception

    async def test_key_matched_among_multiple(self):
        from rag_api.dependencies import require_content_access

        request = self._make_request(api_key="key-2")
        settings = self._make_settings(m2m_api_keys="key-1,key-2,key-3")

        await require_content_access(request=request, settings=settings)  # no exception

    async def test_missing_header_raises_401(self):
        from rag_api.dependencies import require_content_access

        request = self._make_request(api_key=None)
        settings = self._make_settings(m2m_api_keys="some-key")

        with pytest.raises(HTTPException) as exc_info:
            await require_content_access(request=request, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_invalid_key_raises_401(self):
        from rag_api.dependencies import require_content_access

        request = self._make_request(api_key="wrong-key")
        settings = self._make_settings(m2m_api_keys="correct-key")

        with pytest.raises(HTTPException) as exc_info:
            await require_content_access(request=request, settings=settings)

        assert exc_info.value.status_code == 401

    async def test_missing_config_raises_500(self):
        from rag_api.dependencies import require_content_access

        request = self._make_request(api_key="any-key")
        settings = self._make_settings(m2m_api_keys=None)

        with pytest.raises(HTTPException) as exc_info:
            await require_content_access(request=request, settings=settings)

        assert exc_info.value.status_code == 500

    async def test_auth_disabled_bypasses_all_checks(self):
        from rag_api.dependencies import require_content_access

        request = self._make_request(api_key=None)
        settings = self._make_settings(auth_disabled=True, m2m_api_keys=None)

        await require_content_access(request=request, settings=settings)  # no exception

    async def test_keys_with_whitespace_still_match(self):
        from rag_api.dependencies import require_content_access

        request = self._make_request(api_key="my-key")
        settings = self._make_settings(m2m_api_keys=" my-key , other-key ")

        await require_content_access(request=request, settings=settings)  # no exception

    async def _with_token(self, scopes, **settings):
        from rag_api.auth import Identity
        from rag_api.dependencies import require_content_access

        request = MagicMock(headers={"Authorization": "Bearer token"})
        request.app.state.authenticate = AsyncMock(
            return_value=Identity(user_id="robot", scopes=frozenset(scopes))
        )
        await require_content_access(request, self._make_settings(**settings))
        return request

    async def test_token_with_the_permission_passes(self):
        request = await self._with_token({"docs", "x"}, content_scope="docs")
        assert request.state.content_client == "token:robot"

    async def test_token_without_the_permission_is_403(self):
        with pytest.raises(HTTPException) as exc_info:
            await self._with_token({"docs-read"}, content_scope="docs")
        assert exc_info.value.status_code == 403

    async def test_tokens_do_not_manage_content_unless_enabled(self):
        with pytest.raises(HTTPException) as exc_info:
            await self._with_token({"docs"}, m2m_api_keys="key")
        assert exc_info.value.status_code == 401

    async def test_a_bad_key_is_not_rescued_by_a_token(self):
        from rag_api.dependencies import require_content_access

        request = MagicMock(
            headers={"X-API-Key": "wrong", "Authorization": "Bearer token"}
        )
        with pytest.raises(HTTPException) as exc_info:
            await require_content_access(
                request, self._make_settings(m2m_api_keys="k", content_scope="docs")
            )
        assert exc_info.value.status_code == 401

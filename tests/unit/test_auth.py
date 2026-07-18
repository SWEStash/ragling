"""
Unit tests for authentication helpers and dependencies.

Tests cover:
- validate_internal_jwt: valid HS256 token, expired, tampered, missing sub, missing secret
- get_current_user: missing header, malformed header, AUTH_DISABLED bypass,
  valid JWT → user creation, valid JWT → existing user returned,
  X-Service-Key path (valid, missing X-User-Id, invalid key, unconfigured)
- validate_api_key: key present/absent in allowed list
- require_api_key: dependency raises 401/500 or passes; AUTH_DISABLED bypass
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import jwt
import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════════════════════
# 1. validate_internal_jwt
# ═══════════════════════════════════════════════════════════════════════════


class TestValidateInternalJWT:
    """Tests for rag_api.services.auth.validate_internal_jwt."""

    _SECRET = "test-secret-key-with-enough-length-32b"

    def _make_token(self, payload: dict, secret: str = _SECRET) -> str:
        return jwt.encode(payload, secret, algorithm="HS256")

    def _make_settings(self, secret=_SECRET) -> MagicMock:
        s = MagicMock()
        s.ASSISTANT_JWT_SECRET = secret
        return s

    def test_valid_token_returns_payload(self):
        from rag_api.services.auth import validate_internal_jwt

        exp = datetime.now(timezone.utc) + timedelta(hours=1)
        token = self._make_token({"sub": "42", "email": "u@x.com", "exp": exp})
        result = validate_internal_jwt(token, self._make_settings())

        assert result["sub"] == "42"
        assert result["email"] == "u@x.com"

    def test_expired_token_raises_401(self):
        from rag_api.services.auth import validate_internal_jwt

        exp = datetime.now(timezone.utc) - timedelta(seconds=1)
        token = self._make_token({"sub": "42", "exp": exp})

        with pytest.raises(HTTPException) as exc_info:
            validate_internal_jwt(token, self._make_settings())

        assert exc_info.value.status_code == 401
        assert "expired" in exc_info.value.detail.lower()

    def test_tampered_signature_raises_401(self):
        from rag_api.services.auth import validate_internal_jwt

        exp = datetime.now(timezone.utc) + timedelta(hours=1)
        token = self._make_token({"sub": "42", "exp": exp}, secret="other-secret-key-with-enough-len-32b")

        with pytest.raises(HTTPException) as exc_info:
            validate_internal_jwt(token, self._make_settings())

        assert exc_info.value.status_code == 401
        assert "invalid" in exc_info.value.detail.lower()

    def test_missing_sub_claim_raises_401(self):
        from rag_api.services.auth import validate_internal_jwt

        exp = datetime.now(timezone.utc) + timedelta(hours=1)
        # sub is missing
        token = self._make_token({"email": "u@x.com", "exp": exp})

        with pytest.raises(HTTPException) as exc_info:
            validate_internal_jwt(token, self._make_settings())

        assert exc_info.value.status_code == 401

    def test_missing_exp_claim_raises_401(self):
        from rag_api.services.auth import validate_internal_jwt

        # exp is missing
        token = self._make_token({"sub": "42"})

        with pytest.raises(HTTPException) as exc_info:
            validate_internal_jwt(token, self._make_settings())

        assert exc_info.value.status_code == 401

    def test_unconfigured_secret_raises_500(self):
        from rag_api.services.auth import validate_internal_jwt

        settings = self._make_settings(secret=None)
        exp = datetime.now(timezone.utc) + timedelta(hours=1)
        token = self._make_token({"sub": "42", "exp": exp})

        with pytest.raises(HTTPException) as exc_info:
            validate_internal_jwt(token, settings)

        assert exc_info.value.status_code == 500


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
    ) -> MagicMock:
        request = MagicMock()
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

    async def test_valid_jwt_returns_existing_user(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        existing_user = MagicMock(spec=User)
        existing_user.external_id = "42"

        request = self._make_request(authorization="Bearer valid-jwt")
        db = self._make_db(existing_user=existing_user)
        settings = self._make_settings()

        with patch(
            "rag_api.dependencies.validate_internal_jwt",
            return_value={"sub": "42", "email": "u@x.com"},
        ):
            result = await get_current_user(request=request, db=db, settings=settings)

        assert result.external_id == "42"
        db.add.assert_not_called()

    async def test_valid_jwt_creates_new_user(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization="Bearer new-user-jwt")
        db = self._make_db(existing_user=None)
        settings = self._make_settings()

        with patch(
            "rag_api.dependencies.validate_internal_jwt",
            return_value={"sub": "99"},
        ):
            await get_current_user(request=request, db=db, settings=settings)

        db.add.assert_called_once()
        db.commit.assert_called_once()
        db.refresh.assert_called_once()

    async def test_invalid_jwt_propagates_401(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(authorization="Bearer bad-token")
        db = self._make_db()
        settings = self._make_settings()

        with patch(
            "rag_api.dependencies.validate_internal_jwt",
            side_effect=HTTPException(status_code=401, detail="Invalid token"),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 401

    # --- X-Service-Key (Trusted service) path ---

    async def test_service_key_valid_returns_user(self):
        from rag_api.dependencies import get_current_user
        from rag_api.models.db import User

        existing_user = MagicMock(spec=User)
        existing_user.external_id = "42"

        request = self._make_request(
            service_key="my-service-key", user_id="42"
        )
        db = self._make_db(existing_user=existing_user)
        settings = self._make_settings(service_service_key="my-service-key")

        result = await get_current_user(request=request, db=db, settings=settings)

        assert result.external_id == "42"

    async def test_service_key_invalid_user_id_format_raises_400(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(
            service_key="my-service-key", user_id="service-user-7"
        )
        db = self._make_db()
        settings = self._make_settings(service_service_key="my-service-key")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 400
        assert "numeric" in exc_info.value.detail.lower()

    async def test_service_key_user_id_path_traversal_raises_400(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(
            service_key="my-service-key", user_id="../admin"
        )
        db = self._make_db()
        settings = self._make_settings(service_service_key="my-service-key")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 400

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

    async def test_service_key_user_id_zero_raises_400(self):
        from rag_api.dependencies import get_current_user

        request = self._make_request(service_key="my-service-key", user_id="0")
        db = self._make_db()
        settings = self._make_settings(service_service_key="my-service-key")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 400
        assert "range" in exc_info.value.detail.lower()

    async def test_service_key_user_id_overflow_raises_400(self):
        from rag_api.dependencies import get_current_user

        overflow_id = str(2**64)  # exceeds int64 max
        request = self._make_request(service_key="my-service-key", user_id=overflow_id)
        db = self._make_db()
        settings = self._make_settings(service_service_key="my-service-key")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(request=request, db=db, settings=settings)

        assert exc_info.value.status_code == 400
        assert "range" in exc_info.value.detail.lower()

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
# 3b. validate_webhook_signature
# ═══════════════════════════════════════════════════════════════════════════


class TestValidateWebhookSignature:
    """Tests for rag_api.services.auth.validate_webhook_signature."""

    _SECRET = "test-webhook-secret-32-chars-xxxxx"
    _BODY = b'{"event":"entry.update","entry":{"id":1}}'

    def _sig(self, body: bytes = None, secret: str = None) -> str:
        import hashlib
        import hmac as _hmac

        return _hmac.new(
            (secret or self._SECRET).encode(),
            body if body is not None else self._BODY,
            hashlib.sha256,
        ).hexdigest()

    def test_accepts_correct_signature(self):
        from rag_api.services.auth import validate_webhook_signature

        assert validate_webhook_signature(self._BODY, self._sig(), self._SECRET) is True

    def test_rejects_wrong_signature(self):
        from rag_api.services.auth import validate_webhook_signature

        assert (
            validate_webhook_signature(self._BODY, "0" * 64, self._SECRET) is False
        )

    def test_rejects_tampered_body(self):
        from rag_api.services.auth import validate_webhook_signature

        good = self._sig()
        tampered = self._BODY + b"x"
        assert validate_webhook_signature(tampered, good, self._SECRET) is False

    def test_rejects_wrong_secret(self):
        from rag_api.services.auth import validate_webhook_signature

        good = self._sig(secret="other-secret")
        assert validate_webhook_signature(self._BODY, good, self._SECRET) is False

    def test_rejects_empty_signature(self):
        from rag_api.services.auth import validate_webhook_signature

        assert validate_webhook_signature(self._BODY, "", self._SECRET) is False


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

        request = self._make_request(api_key=None)
        settings = self._make_settings(auth_disabled=True, m2m_api_keys=None)

        await require_api_key(request=request, settings=settings)  # no exception

    async def test_keys_with_whitespace_still_match(self):
        from rag_api.dependencies import require_api_key

        request = self._make_request(api_key="my-key")
        settings = self._make_settings(m2m_api_keys=" my-key , other-key ")

        await require_api_key(request=request, settings=settings)  # no exception


# ═══════════════════════════════════════════════════════════════════════════
# 5. require_cms_signature dependency
# ═══════════════════════════════════════════════════════════════════════════


class TestRequireCmsSignature:
    """Tests for rag_api.dependencies.require_cms_signature."""

    _SECRET = "webhook-secret-32chars-xxxxxxxxxxx"
    _BODY = b'{"event":"entry.update"}'

    def _sig(self) -> str:
        import hashlib
        import hmac as _hmac

        return _hmac.new(self._SECRET.encode(), self._BODY, hashlib.sha256).hexdigest()

    def _make_request(self, signature=None, body=None) -> MagicMock:
        request = MagicMock()
        headers = {}
        if signature is not None:
            headers["X-CMS-Signature"] = signature
        request.headers = headers
        request.body = AsyncMock(return_value=body if body is not None else self._BODY)
        return request

    def _make_settings(
        self, *, secret=_SECRET, is_production=False, auth_disabled=False
    ) -> MagicMock:
        s = MagicMock()
        s.CMS_WEBHOOK_SECRET = secret
        s.IS_PRODUCTION = is_production
        s.AUTH_DISABLED = auth_disabled
        return s

    async def test_auth_disabled_bypasses(self):
        from rag_api.dependencies import require_cms_signature

        request = self._make_request(signature=None)
        settings = self._make_settings(auth_disabled=True, secret=None)
        await require_cms_signature(request=request, settings=settings)

    async def test_dev_no_secret_skipped(self):
        from rag_api.dependencies import require_cms_signature

        request = self._make_request(signature=None)
        settings = self._make_settings(secret=None, is_production=False)
        await require_cms_signature(request=request, settings=settings)

    async def test_production_missing_secret_raises_500(self):
        from rag_api.dependencies import require_cms_signature

        request = self._make_request(signature="anything")
        settings = self._make_settings(secret=None, is_production=True)
        with pytest.raises(HTTPException) as exc_info:
            await require_cms_signature(request=request, settings=settings)
        assert exc_info.value.status_code == 500

    async def test_missing_signature_header_raises_401(self):
        from rag_api.dependencies import require_cms_signature

        request = self._make_request(signature=None)
        settings = self._make_settings()
        with pytest.raises(HTTPException) as exc_info:
            await require_cms_signature(request=request, settings=settings)
        assert exc_info.value.status_code == 401

    async def test_valid_signature_passes(self):
        from rag_api.dependencies import require_cms_signature

        request = self._make_request(signature=self._sig())
        settings = self._make_settings()
        await require_cms_signature(request=request, settings=settings)

    async def test_invalid_signature_raises_401(self):
        from rag_api.dependencies import require_cms_signature

        request = self._make_request(signature="0" * 64)
        settings = self._make_settings()
        with pytest.raises(HTTPException) as exc_info:
            await require_cms_signature(request=request, settings=settings)
        assert exc_info.value.status_code == 401

    async def test_tampered_body_raises_401(self):
        from rag_api.dependencies import require_cms_signature

        request = self._make_request(signature=self._sig(), body=self._BODY + b"x")
        settings = self._make_settings()
        with pytest.raises(HTTPException) as exc_info:
            await require_cms_signature(request=request, settings=settings)
        assert exc_info.value.status_code == 401

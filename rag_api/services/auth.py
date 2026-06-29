import hashlib
import hmac

import jwt as _jwt
from fastapi import HTTPException, status

from rag_api.config import Settings


# ---------------------------------------------------------------------------
# Internal JWT authentication - User authentication (HS256)
# ---------------------------------------------------------------------------


def validate_internal_jwt(token: str, settings: Settings) -> dict:
    """
    Decode and validate an HS256 JWT minted by the frontend gateway.

    Raises HTTPException 500 if the secret is not configured,
    401 if the token is expired or invalid.
    """
    if not settings.ASSISTANT_JWT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="JWT secret not configured",
        )
    try:
        return _jwt.decode(
            token,
            settings.ASSISTANT_JWT_SECRET,
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
    except _jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except _jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------------------
# API key authentication - Machine-to-machine clients
# ---------------------------------------------------------------------------


def validate_api_key(key: str, valid_keys: list[str]) -> bool:
    """Constant-time check of a submitted key against a list of valid keys."""
    return any(hmac.compare_digest(key, vk) for vk in valid_keys)


# ---------------------------------------------------------------------------
# Webhook signature verification (HMAC-SHA256)
# ---------------------------------------------------------------------------


def validate_webhook_signature(raw_body: bytes, signature: str, secret: str) -> bool:
    """Constant-time check that hex(HMAC-SHA256(secret, raw_body)) == signature."""
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)

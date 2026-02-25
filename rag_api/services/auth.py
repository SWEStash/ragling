import hashlib
import hmac
import threading

import httpx
from cachetools import TTLCache
from fastapi import HTTPException, status

from rag_api.config import Settings

# ---------------------------------------------------------------------------
# CMS authentication - Machine-to-machine (webhooks) and user authentication (JWT)
# ---------------------------------------------------------------------------


def verify_cms_signature(secret: str, body: bytes, header_value: str) -> bool:
    """
    Validate a CMS webhook signature.

    CMS computes the signature as SHA-512(secret + raw_body) and sends the
    hex digest in the X-CMS-Signature header.
    """
    body_str = body.decode("utf-8")
    expected = hashlib.sha512(f"{secret}{body_str}".encode("utf-8")).hexdigest()
    return hmac.compare_digest(expected, header_value)


_cache: TTLCache = TTLCache(maxsize=1000, ttl=60)
_lock = threading.Lock()


async def validate_cms_token(token: str, settings: Settings) -> dict:
    """
    Validate a JWT from CMS calling /api/users/me.

    Caches responses for 60 seconds to reduce load on CMS.
    Raises HTTPException 401 if token is invalid/expired,
    or 503 if the auth service is unavailable.
    """
    with _lock:
        if token in _cache:
            return _cache[token]

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{settings.CMS_URL}/api/users/me",
                headers={"Authorization": f"Bearer {token}"},
                timeout=10.0,
            )
    except (httpx.ConnectError, httpx.TimeoutException) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service not available",
        ) from exc

    if response.status_code in (401, 403):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invalid or expired",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not response.is_success:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service not available",
        )

    user_data = response.json()
    with _lock:
        _cache[token] = user_data
    return user_data


# ---------------------------------------------------------------------------
# API key authentication - Machine-to-machine clients
# ---------------------------------------------------------------------------


def validate_api_key(key: str, valid_keys: list[str]) -> bool:
    """Constant-time check of a submitted key against a list of valid keys."""
    return any(hmac.compare_digest(key, vk) for vk in valid_keys)

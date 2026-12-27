"""Tokens issued by any OpenID Connect provider, checked with its public keys."""

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

import httpx
import jwt

from rag_api.auth.base import (
    AuthConfigError,
    AuthSpec,
    AuthUnavailable,
    Identity,
    InvalidToken,
    identity_from_claims,
)

if TYPE_CHECKING:
    from rag_api.config import Settings

logger = logging.getLogger(__name__)

# Public key algorithms only. Accepting HS256 here would let anyone sign tokens
# using the published key as the secret.
ALGORITHMS = frozenset(
    "RS256 RS384 RS512 PS256 PS384 PS512 ES256 ES384 ES512 EdDSA".split()
)
_PUBLIC_KEY_TYPES = {"RSA", "EC", "OKP"}
KEYS_TTL = 3600
# Between requests to the provider, whatever tokens arrive.
MIN_REFRESH_INTERVAL = 30
CLOCK_SKEW = 30


def _now() -> float:
    return time.monotonic()


class OidcAuthenticator:
    def __init__(
        self,
        issuer: str,
        audiences: list[str],
        user_claim: str = "sub",
        jwks_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.issuer = issuer
        self.audiences = audiences
        self.user_claim = user_claim
        self.jwks_url = jwks_url
        self._transport = transport
        self._keys: list[dict[str, Any]] = []
        self._fetched_at: float | None = None
        self._tried_at: float | None = None
        self._lock = asyncio.Lock()

    async def __call__(self, token: str) -> Identity:
        try:
            header = jwt.get_unverified_header(token)
            algorithm = header.get("alg")
            if algorithm not in ALGORITHMS:
                raise InvalidToken(f"Algorithm {algorithm!r} is not accepted")
            jwk = await self._find_key(header.get("kid"))
            if jwk.get("alg", algorithm) != algorithm:
                raise InvalidToken("The key is for another algorithm")
            claims = jwt.decode(
                token,
                jwt.PyJWK(jwk, algorithm),
                algorithms=[algorithm],
                issuer=self.issuer,
                audience=self.audiences,
                leeway=CLOCK_SKEW,
                options={"require": ["exp", "iss", "aud"]},
            )
        except (jwt.PyJWTError, ValueError) as exc:
            raise InvalidToken(str(exc)) from exc
        return identity_from_claims(claims, self.user_claim)

    async def _find_key(self, kid: str | None) -> dict[str, Any]:
        key = self._lookup(kid)
        if key is None or self._expired():
            async with self._lock:
                # Another request may have refreshed them while this one waited.
                if (self._lookup(kid) is None or self._expired()) and self._may_try():
                    await self._refresh()
            key = self._lookup(kid)
        if key is not None:
            return key
        if not self._keys:
            raise AuthUnavailable("The identity provider's keys are not available")
        raise InvalidToken("Signed with an unknown key")

    def _lookup(self, kid: str | None) -> dict[str, Any] | None:
        if kid is None:
            return self._keys[0] if len(self._keys) == 1 else None
        return next((k for k in self._keys if k.get("kid") == kid), None)

    def _expired(self) -> bool:
        return self._fetched_at is None or _now() - self._fetched_at > KEYS_TTL

    def _may_try(self) -> bool:
        return self._tried_at is None or _now() - self._tried_at > MIN_REFRESH_INTERVAL

    async def _refresh(self) -> None:
        """Fetch the keys. When it fails, the known ones stay in use."""
        self._tried_at = _now()
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=5) as http:
                url = self.jwks_url or await self._discover(http)
                response = await http.get(url)
                response.raise_for_status()
                self._keys = [
                    key
                    for key in response.json()["keys"]
                    if key.get("kty") in _PUBLIC_KEY_TYPES
                    and key.get("use", "sig") == "sig"
                ]
            self._fetched_at = _now()
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
            logger.error("Could not get the keys of %s: %r", self.issuer, e)

    async def _discover(self, http: httpx.AsyncClient) -> str:
        response = await http.get(
            f"{self.issuer.rstrip('/')}/.well-known/openid-configuration"
        )
        response.raise_for_status()
        metadata = response.json()
        if metadata["issuer"] != self.issuer:
            raise ValueError(
                f"AUTH_OIDC_ISSUER is {self.issuer!r} but the provider calls itself "
                f"{metadata['issuer']!r}. They must be identical"
            )
        url = metadata["jwks_uri"]
        if self.issuer.startswith("https://") and not url.startswith("https://"):
            raise ValueError(f"The provider's keys are not served over https: {url}")
        return url


def _build(settings: "Settings") -> OidcAuthenticator:
    issuer = (settings.AUTH_OIDC_ISSUER or "").strip()
    audiences = [
        a.strip() for a in (settings.AUTH_OIDC_AUDIENCE or "").split(",") if a.strip()
    ]
    if not issuer:
        raise AuthConfigError("AUTH_PROVIDER=oidc needs AUTH_OIDC_ISSUER")
    if not audiences:
        # Without it, a token issued for any other app of the same provider would do.
        raise AuthConfigError("AUTH_PROVIDER=oidc needs AUTH_OIDC_AUDIENCE")
    if settings.IS_PRODUCTION and not issuer.startswith("https://"):
        raise AuthConfigError("AUTH_OIDC_ISSUER must use https in production")
    return OidcAuthenticator(
        issuer=issuer,
        audiences=audiences,
        user_claim=settings.AUTH_OIDC_USER_CLAIM,
        jwks_url=settings.AUTH_OIDC_JWKS_URL,
    )


SPEC = AuthSpec(name="oidc", build=_build)

"""Tokens signed by your own backend with a secret it shares with the service."""

from typing import TYPE_CHECKING

import jwt

from rag_api.auth.base import (
    Authenticator,
    AuthSpec,
    AuthUnavailable,
    Identity,
    InvalidToken,
    identity_from_claims,
)

if TYPE_CHECKING:
    from rag_api.config import Settings


def _build(settings: "Settings") -> Authenticator:
    secret = settings.ASSISTANT_JWT_SECRET

    async def authenticate(token: str) -> Identity:
        if not secret:
            raise AuthUnavailable("ASSISTANT_JWT_SECRET is not set")
        try:
            claims = jwt.decode(
                token,
                secret,
                algorithms=["HS256"],
                options={"require": ["exp", "sub"]},
            )
        except jwt.InvalidTokenError as exc:
            raise InvalidToken(str(exc)) from exc
        return identity_from_claims(claims)

    return authenticate


SPEC = AuthSpec(name="shared_secret", build=_build)

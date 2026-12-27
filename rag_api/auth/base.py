"""What an authentication method has to provide to be usable by the service."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rag_api.config import Settings


class AuthConfigError(ValueError):
    """The selected method cannot be used with the current configuration."""


class InvalidToken(Exception):
    """The token does not identify anybody. The caller gets a 401."""


class AuthUnavailable(Exception):
    """Tokens cannot be checked right now. The caller gets a 503."""


@dataclass(frozen=True)
class Identity:
    # Stable and unique: conversations and memories hang from it. Up to 255 characters.
    user_id: str
    name: str | None = None
    scopes: frozenset[str] = frozenset()


# Receives the bearer token. Raises InvalidToken or AuthUnavailable.
Authenticator = Callable[[str], Awaitable[Identity]]


@dataclass(frozen=True)
class AuthSpec:
    name: str
    # Called once, at startup. Raise AuthConfigError to stop it.
    build: Callable[["Settings"], Authenticator]


def identity_from_claims(claims: dict[str, Any], user_claim: str = "sub") -> Identity:
    user_id = claims.get(user_claim)
    if not isinstance(user_id, str) or not user_id:
        raise InvalidToken(f"Token has no usable {user_claim!r} claim")
    scopes: set[str] = set()
    # Providers do not agree on the claim, nor on whether it is a list.
    for claim in ("scope", "scp", "permissions"):
        value = claims.get(claim)
        if isinstance(value, str):
            scopes.update(value.split())
        elif isinstance(value, list):
            scopes.update(v for v in value if isinstance(v, str))
    name = claims.get("name")
    return Identity(
        user_id=user_id,
        name=name if isinstance(name, str) else None,
        scopes=frozenset(scopes),
    )

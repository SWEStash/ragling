"""Who is calling. One method, chosen with AUTH_PROVIDER, reads the bearer tokens.

Other packages can add methods through the entry point group ``ragling.auth``.
"""

from functools import lru_cache
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

from rag_api.auth import oidc, shared_secret
from rag_api.auth.base import (
    AuthConfigError,
    Authenticator,
    AuthSpec,
    AuthUnavailable,
    Identity,
    InvalidToken,
)

if TYPE_CHECKING:
    from rag_api.config import Settings

ENTRY_POINT_GROUP = "ragling.auth"

_BUILTIN = (shared_secret, oidc)


@lru_cache(maxsize=1)
def available_authenticators() -> dict[str, AuthSpec]:
    """Every known method by name. External ones cannot replace a built-in."""
    specs = {module.SPEC.name: module.SPEC for module in _BUILTIN}
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        spec = entry_point.load()
        specs.setdefault(spec.name, spec)
    return specs


def build_authenticator(settings: "Settings") -> Authenticator:
    specs = available_authenticators()
    if settings.AUTH_PROVIDER not in specs:
        raise AuthConfigError(
            f"Unknown AUTH_PROVIDER {settings.AUTH_PROVIDER!r}. "
            f"Available: {', '.join(sorted(specs))}"
        )
    return specs[settings.AUTH_PROVIDER].build(settings)


__all__ = [
    "AuthConfigError",
    "AuthSpec",
    "AuthUnavailable",
    "Authenticator",
    "Identity",
    "InvalidToken",
    "available_authenticators",
    "build_authenticator",
]

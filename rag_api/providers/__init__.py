"""Pluggable AI providers.

Built-in providers live in this package, one module each. Other packages can add
their own by exposing a ``ProviderSpec`` under the ``ragling.providers`` entry
point group, with no change here.
"""

from functools import lru_cache
from importlib.metadata import entry_points

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag_api.providers import (
    anthropic,
    azure_openai,
    bedrock,
    google,
    mistral,
    ollama,
    openai,
)
from rag_api.providers.base import (
    ChatOptions,
    ProviderConfig,
    ProviderConfigError,
    ProviderSpec,
)

ENTRY_POINT_GROUP = "ragling.providers"

_BUILTIN = (openai, azure_openai, anthropic, google, bedrock, mistral, ollama)


@lru_cache(maxsize=1)
def available_providers() -> dict[str, ProviderSpec]:
    """Every known provider by name. External ones cannot replace a built-in."""
    specs = {module.SPEC.name: module.SPEC for module in _BUILTIN}
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        spec = entry_point.load()
        specs.setdefault(spec.name, spec)
    return specs


def get_provider(name: str) -> ProviderSpec:
    providers = available_providers()
    if name not in providers:
        raise ProviderConfigError(
            f"Unknown AI provider {name!r}. Available: {', '.join(sorted(providers))}"
        )
    return providers[name]


def _checked(name: str, config: ProviderConfig) -> ProviderSpec:
    spec = get_provider(name)
    missing = [f for f in spec.requires if not getattr(config, f)]
    if missing:
        raise ProviderConfigError(f"Provider {name!r} needs: {', '.join(missing)}")
    return spec


def build_chat_model(
    provider: str, model: str, config: ProviderConfig, options: ChatOptions
) -> BaseChatModel:
    return _checked(provider, config).build_chat(model, config, options)


def build_embeddings(
    provider: str, model: str, config: ProviderConfig, dimensions: int
) -> Embeddings:
    spec = _checked(provider, config)
    if spec.build_embeddings is None:
        raise ProviderConfigError(
            f"Provider {provider!r} has no embeddings API. "
            "Set AI_SERVICE_EMBEDDING_PROVIDER to a different one."
        )
    return spec.build_embeddings(model, config, dimensions)


__all__ = [
    "ChatOptions",
    "ProviderConfig",
    "ProviderConfigError",
    "ProviderSpec",
    "available_providers",
    "build_chat_model",
    "build_embeddings",
    "get_provider",
]

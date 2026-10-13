"""What an AI provider has to declare to be usable by the service."""

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel


class ProviderConfigError(ValueError):
    """The selected provider cannot be used with the current configuration."""


@dataclass(frozen=True)
class ProviderConfig:
    """Connection settings handed to a provider's builders."""

    api_key: str | None = None
    endpoint: str | None = None
    api_version: str | None = None
    region: str | None = None


@dataclass(frozen=True)
class ChatOptions:
    """Provider-neutral chat knobs. Each builder maps the ones it supports."""

    streaming: bool = True
    max_retries: int = 3
    timeout: float | None = None
    # Passed to the client class untouched, for provider-specific tuning.
    extra: dict[str, Any] = field(default_factory=dict)


ChatBuilder = Callable[[str, ProviderConfig, ChatOptions], BaseChatModel]
EmbeddingsBuilder = Callable[[str, ProviderConfig, int], Embeddings]


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    build_chat: ChatBuilder
    # None when the vendor has no embeddings API.
    build_embeddings: EmbeddingsBuilder | None = None
    # ProviderConfig fields that must be set.
    requires: tuple[str, ...] = ("api_key",)
    # How this vendor reports that a safety filter stopped the exchange.
    stop_reason_keys: tuple[str, ...] = ()
    content_filter_stop_reasons: frozenset[str] = frozenset()
    content_filter_error_markers: tuple[str, ...] = ()


def import_client(module: str, attr: str, extra: str) -> Any:
    """Import a vendor client, naming the extra to install when it is missing."""
    try:
        return getattr(importlib.import_module(module), attr)
    except ModuleNotFoundError as exc:
        raise ProviderConfigError(
            f"{module} is not installed. Run: uv sync --extra {extra}"
        ) from exc

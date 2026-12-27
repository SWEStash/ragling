"""Contract tests: every provider builds its real client from neutral settings."""

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage

from rag_api import providers
from rag_api.providers import (
    ChatOptions,
    ProviderConfig,
    ProviderConfigError,
    ProviderSpec,
)

pytestmark = pytest.mark.unit

CONFIGS = {
    "openai": ProviderConfig(api_key="k", endpoint="http://localhost/v1"),
    "azure_openai": ProviderConfig(
        api_key="k", endpoint="https://x.example.com", api_version="2024-10-21"
    ),
    "anthropic": ProviderConfig(api_key="k"),
    "google": ProviderConfig(api_key="k"),
    "bedrock": ProviderConfig(region="us-east-1"),
    "mistral": ProviderConfig(api_key="k"),
    "ollama": ProviderConfig(),
}
CHAT_ONLY = {"anthropic"}
# Bedrock infers the vendor from the model id, so it needs a realistic one.
MODELS = {"bedrock": "amazon.nova-lite-v1:0"}


@pytest.fixture(autouse=True)
def _fresh_registry():
    providers.available_providers.cache_clear()
    yield
    providers.available_providers.cache_clear()


def _build_or_skip(build, *args):
    """Optional providers are skipped when not installed. CI installs them all."""
    try:
        return build(*args)
    except ProviderConfigError as exc:
        if "is not installed" in str(exc):
            pytest.skip(str(exc))
        raise


def test_every_builtin_has_a_contract_config():
    assert set(CONFIGS) == set(providers.available_providers())


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("streaming", [True, False])
def test_builds_chat_model(name, streaming):
    model = _build_or_skip(
        providers.build_chat_model,
        name,
        MODELS.get(name, "test-model"),
        CONFIGS[name],
        ChatOptions(streaming=streaming, timeout=30),
    )
    assert isinstance(model, BaseChatModel)


@pytest.mark.parametrize("name", sorted(set(CONFIGS) - CHAT_ONLY))
def test_builds_embeddings(name):
    built = _build_or_skip(
        providers.build_embeddings, name, "test-embed", CONFIGS[name], 768
    )
    assert isinstance(built, Embeddings)


def test_chat_only_provider_explains_how_to_get_embeddings():
    with pytest.raises(ProviderConfigError, match="AI_SERVICE_EMBEDDING_PROVIDER"):
        providers.build_embeddings("anthropic", "m", CONFIGS["anthropic"], 768)


def test_missing_setting_is_named():
    with pytest.raises(ProviderConfigError, match="endpoint, api_version"):
        providers.build_chat_model(
            "azure_openai", "m", ProviderConfig(api_key="k"), ChatOptions()
        )


def test_unknown_provider_lists_the_available_ones():
    with pytest.raises(ProviderConfigError, match="openai"):
        providers.get_provider("nope")


def _entry_point(spec):
    class EntryPoint:
        def load(self):
            return spec

    return EntryPoint()


def test_external_provider_is_discovered(monkeypatch):
    spec = ProviderSpec(name="custom", build_chat=lambda *a: None, requires=())
    monkeypatch.setattr(providers, "entry_points", lambda group: [_entry_point(spec)])
    assert providers.get_provider("custom") is spec


def test_external_provider_cannot_replace_a_builtin(monkeypatch):
    fake = ProviderSpec(name="openai", build_chat=lambda *a: None)
    monkeypatch.setattr(providers, "entry_points", lambda group: [_entry_point(fake)])
    assert providers.get_provider("openai") is not fake


def test_missing_client_names_the_extra():
    from rag_api.providers.base import import_client

    with pytest.raises(ProviderConfigError, match="uv sync --extra foo"):
        import_client("package_that_does_not_exist", "X", "foo")


@pytest.mark.parametrize(
    "metadata",
    [
        {"finish_reason": "content_filter"},
        {"finish_reason": "SAFETY"},
        {"stop_reason": "refusal"},
        {"stopReason": "guardrail_intervened"},
    ],
)
def test_filtered_completions_are_recognised(metadata):
    from rag_api.services.chat import _is_content_filtered_message

    message = AIMessage(content="", response_metadata=metadata)
    assert _is_content_filtered_message(message)


@pytest.mark.parametrize(
    ("extra", "expected"), [({}, 16384), ({"num_ctx": 8192}, 8192)]
)
def test_ollama_context_fits_the_documents(extra, expected):
    """Ollama's own default is 4,096 tokens without a GPU, and it cuts longer
    prompts without an error."""
    pytest.importorskip("langchain_ollama")
    model = providers.build_chat_model(
        "ollama", "qwen3:4b", ProviderConfig(), ChatOptions(extra=extra)
    )
    assert model.num_ctx == expected

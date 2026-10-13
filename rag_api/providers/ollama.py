"""Models served locally by Ollama: no key and no per-token cost."""

from rag_api.providers.base import (
    ChatOptions,
    ProviderConfig,
    ProviderSpec,
    import_client,
)

DEFAULT_ENDPOINT = "http://localhost:11434"


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    client = import_client("langchain_ollama", "ChatOllama", "ollama")
    return client(
        model=model,
        base_url=config.endpoint or DEFAULT_ENDPOINT,
        disable_streaming=not options.streaming,
        client_kwargs={"timeout": options.timeout},
        **options.extra,
    )


def build_embeddings(model: str, config: ProviderConfig, dimensions: int):
    client = import_client("langchain_ollama", "OllamaEmbeddings", "ollama")
    return client(model=model, base_url=config.endpoint or DEFAULT_ENDPOINT)


SPEC = ProviderSpec(
    name="ollama",
    build_chat=build_chat,
    build_embeddings=build_embeddings,
    requires=(),
)

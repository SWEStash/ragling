"""Models served locally by Ollama: no key and no per-token cost."""

from rag_api.providers.base import (
    ChatOptions,
    ProviderConfig,
    ProviderSpec,
    import_client,
)

DEFAULT_ENDPOINT = "http://localhost:11434"
# Room for the documents of a long conversation. Without a GPU, Ollama's own default
# is 4,096 tokens, and it cuts longer prompts without an error.
DEFAULT_CONTEXT = 16384


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    client = import_client("langchain_ollama", "ChatOllama", "ollama")
    return client(
        model=model,
        base_url=config.endpoint or DEFAULT_ENDPOINT,
        disable_streaming=not options.streaming,
        client_kwargs={"timeout": options.timeout},
        **{"num_ctx": DEFAULT_CONTEXT, **options.extra},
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

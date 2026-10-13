"""Mistral AI."""

from rag_api.providers.base import (
    ChatOptions,
    ProviderConfig,
    ProviderSpec,
    import_client,
)


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    client = import_client("langchain_mistralai", "ChatMistralAI", "mistral")
    kwargs = {"timeout": int(options.timeout)} if options.timeout else {}
    return client(
        model_name=model,
        api_key=config.api_key,
        streaming=options.streaming,
        max_retries=options.max_retries,
        **kwargs,
        **options.extra,
    )


def build_embeddings(model: str, config: ProviderConfig, dimensions: int):
    client = import_client("langchain_mistralai", "MistralAIEmbeddings", "mistral")
    return client(model=model, api_key=config.api_key)


SPEC = ProviderSpec(
    name="mistral",
    build_chat=build_chat,
    build_embeddings=build_embeddings,
    stop_reason_keys=("finish_reason",),
)

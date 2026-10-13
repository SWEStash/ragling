"""OpenAI and any endpoint that speaks its API (vLLM, OpenRouter, Azure /openai/v1/...)."""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag_api.providers.base import ChatOptions, ProviderConfig, ProviderSpec


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    return ChatOpenAI(
        model=model,
        base_url=config.endpoint,
        api_key=config.api_key,
        streaming=options.streaming,
        # Off by default for custom base URLs, which would lose token accounting.
        stream_usage=True,
        max_retries=options.max_retries,
        timeout=options.timeout,
        **options.extra,
    )


def build_embeddings(model: str, config: ProviderConfig, dimensions: int):
    return OpenAIEmbeddings(
        model=model, base_url=config.endpoint, api_key=config.api_key
    )


SPEC = ProviderSpec(
    name="openai",
    build_chat=build_chat,
    build_embeddings=build_embeddings,
    stop_reason_keys=("finish_reason",),
    content_filter_stop_reasons=frozenset({"content_filter"}),
    content_filter_error_markers=("content_filter", "content_policy"),
)

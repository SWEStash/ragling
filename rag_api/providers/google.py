"""Google Gemini."""

from rag_api.providers.base import (
    ChatOptions,
    ProviderConfig,
    ProviderSpec,
    import_client,
)


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    client = import_client("langchain_google_genai", "ChatGoogleGenerativeAI", "google")
    return client(
        model=model,
        google_api_key=config.api_key,
        streaming=options.streaming,
        max_retries=options.max_retries,
        timeout=options.timeout,
        **options.extra,
    )


def build_embeddings(model: str, config: ProviderConfig, dimensions: int):
    client = import_client(
        "langchain_google_genai", "GoogleGenerativeAIEmbeddings", "google"
    )
    return client(
        model=model, google_api_key=config.api_key, output_dimensionality=dimensions
    )


SPEC = ProviderSpec(
    name="google",
    build_chat=build_chat,
    build_embeddings=build_embeddings,
    stop_reason_keys=("finish_reason", "finishReason"),
    content_filter_stop_reasons=frozenset(
        {"safety", "prohibited_content", "blocklist"}
    ),
    content_filter_error_markers=(
        "prohibited_content",
        "blockedreason",
        "safety_ratings",
    ),
)

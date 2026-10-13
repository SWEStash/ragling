"""Anthropic. Chat only: pair it with another provider for embeddings."""

from rag_api.providers.base import (
    ChatOptions,
    ProviderConfig,
    ProviderSpec,
    import_client,
)


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    client = import_client("langchain_anthropic", "ChatAnthropic", "anthropic")
    kwargs = {"base_url": config.endpoint} if config.endpoint else {}
    return client(
        model=model,
        api_key=config.api_key,
        streaming=options.streaming,
        max_retries=options.max_retries,
        timeout=options.timeout,
        **kwargs,
        **options.extra,
    )


SPEC = ProviderSpec(
    name="anthropic",
    build_chat=build_chat,
    stop_reason_keys=("stop_reason",),
    content_filter_stop_reasons=frozenset({"refusal"}),
    content_filter_error_markers=("stop_reason: refusal",),
)

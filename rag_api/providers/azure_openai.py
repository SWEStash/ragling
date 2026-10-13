"""Azure OpenAI through its native, api-version based endpoint."""

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from rag_api.providers.base import ChatOptions, ProviderConfig, ProviderSpec


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    return AzureChatOpenAI(
        azure_deployment=model,
        azure_endpoint=config.endpoint,
        api_key=config.api_key,
        api_version=config.api_version,
        streaming=options.streaming,
        stream_usage=True,
        max_retries=options.max_retries,
        timeout=options.timeout,
        **options.extra,
    )


def build_embeddings(model: str, config: ProviderConfig, dimensions: int):
    return AzureOpenAIEmbeddings(
        azure_deployment=model,
        azure_endpoint=config.endpoint,
        api_key=config.api_key,
        api_version=config.api_version,
    )


SPEC = ProviderSpec(
    name="azure_openai",
    build_chat=build_chat,
    build_embeddings=build_embeddings,
    requires=("api_key", "endpoint", "api_version"),
    stop_reason_keys=("finish_reason",),
    content_filter_stop_reasons=frozenset({"content_filter"}),
    content_filter_error_markers=("content_filter", "responsibleaipolicyviolation"),
)

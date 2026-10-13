"""AWS Bedrock. Credentials come from the standard AWS chain, not from an API key."""

from rag_api.providers.base import (
    ChatOptions,
    ProviderConfig,
    ProviderSpec,
    import_client,
)


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    client = import_client("langchain_aws", "ChatBedrockConverse", "bedrock")
    boto_config = import_client("botocore.config", "Config", "bedrock")
    return client(
        model=model,
        region_name=config.region,
        disable_streaming=not options.streaming,
        config=boto_config(
            retries={"max_attempts": options.max_retries},
            read_timeout=options.timeout or 60,
        ),
        **options.extra,
    )


def build_embeddings(model: str, config: ProviderConfig, dimensions: int):
    client = import_client("langchain_aws", "BedrockEmbeddings", "bedrock")
    return client(model_id=model, region_name=config.region)


SPEC = ProviderSpec(
    name="bedrock",
    build_chat=build_chat,
    build_embeddings=build_embeddings,
    requires=("region",),
    stop_reason_keys=("stopReason",),
    content_filter_stop_reasons=frozenset({"content_filtered", "guardrail_intervened"}),
)

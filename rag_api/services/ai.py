import logging
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rag_api.config import get_settings
from rag_api.providers import (
    ChatOptions,
    ProviderConfig,
    build_chat_model,
    build_embeddings,
)

logger = logging.getLogger(__name__)

settings = get_settings()


class SummaryWithLanguage(BaseModel):
    """Structured output for generate_summary_with_language."""

    summary: str = Field(
        description="Brief summary in the content's original language."
    )
    language: str = Field(
        description="ISO 639-1 code of the content language (e.g. 'es', 'en')."
    )


# ---------------------------------------------------------------------------
# LLMs and embeddings
# ---------------------------------------------------------------------------

embedding_model = build_embeddings(
    settings.AI_SERVICE_EMBEDDING_PROVIDER,
    settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
    ProviderConfig(
        api_key=settings.AI_SERVICE_EMBEDDING_API_KEY,
        endpoint=settings.AI_SERVICE_EMBEDDING_ENDPOINT,
        api_version=settings.AI_SERVICE_EMBEDDING_API_VERSION,
        region=settings.AI_SERVICE_EMBEDDING_REGION,
    ),
    settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
)


def create_chat_model(
    deployment_name: str,
    *,
    streaming: bool = True,
    max_retries: int = 3,
    timeout: float | None = None,
    **extra,
) -> BaseChatModel:
    """Create a chat model on the configured provider.

    Public so tests and scripts that need custom knobs (e.g. Ragas requires
    streaming=False) can build a model without importing any vendor package.
    ``extra`` reaches the vendor client untouched.
    """
    return build_chat_model(
        settings.AI_SERVICE_CHAT_MODEL_PROVIDER,
        deployment_name,
        ProviderConfig(
            api_key=settings.AI_SERVICE_API_KEY,
            endpoint=settings.AI_SERVICE_ENDPOINT,
            api_version=settings.AI_SERVICE_API_VERSION,
            region=settings.AI_SERVICE_REGION,
        ),
        ChatOptions(
            streaming=streaming,
            max_retries=max_retries,
            timeout=timeout,
            extra=extra,
        ),
    )


# General tier — RAG generation and tool calling.
chat_model_general = create_chat_model(
    settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME, **settings.AI_SERVICE_CHAT_OPTIONS
)

# Mid tier. Falls back to general via Settings validator.
chat_model_mini = create_chat_model(settings.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME)

# Cheapest tier — simple tasks (titles, indexing summaries).
# Falls back mini → general via Settings validator.
chat_model_nano = create_chat_model(
    settings.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME,
    **settings.AI_SERVICE_CHAT_NANO_OPTIONS,
)


# Eval tier — Ragas metrics and dataset generation.
# Falls back eval → mini → general via Settings validator.
# streaming=False: Ragas expects complete responses.
# Ragas PydanticPrompt detects BaseChatModel via is_langchain_llm() and
# calls agenerate_prompt() directly — always async, no wrapper needed.
chat_model_eval = create_chat_model(
    settings.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME,
    streaming=False,
    max_retries=5,
    timeout=180,
)


@lru_cache(maxsize=1)
def get_ragas_eval_embeddings():
    """Ragas-compatible embeddings using the project's embedding deployment."""
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(embedding_model)


# ---------------------------------------------------------------------------
# LLM-powered content parsing (titles, summaries)
# ---------------------------------------------------------------------------


async def generate_summary(
    text: str,
    title: str | None = None,
    max_length: int = 500,
    model: BaseChatModel = chat_model_nano,
) -> str:
    """Generate a brief summary of the content."""

    messages = [
        SystemMessage(
            content="You are an assistant that generates brief summaries in the content original language."
        ),
        HumanMessage(
            content=(
                f"Generate a brief summary (max {max_length} characters) from the following content "
                f'titled "{title}":\n\n{text}'
                if title
                else f"\n\n{text}"
            )
        ),
    ]
    response = await model.ainvoke(messages)
    return response.content.strip().strip('"')


async def generate_summary_with_language(
    text: str,
    title: str | None = None,
    max_length: int = 500,
    model: BaseChatModel = chat_model_nano,
) -> SummaryWithLanguage:
    """Generate a brief summary and detect the content language in one LLM call."""
    structured_model = model.with_structured_output(SummaryWithLanguage)
    messages = [
        SystemMessage(
            content=(
                "You are an assistant that generates brief summaries and detects content language. "
                f"Respond with a summary (max {max_length} characters) in the content's original "
                "language and the ISO 639-1 code of that language (e.g. 'es', 'en', 'pt')."
            )
        ),
        HumanMessage(
            content=(
                f'Summarize the following content titled "{title}":\n\n{text}'
                if title
                else f"Summarize the following content:\n\n{text}"
            )
        ),
    ]
    return await structured_model.ainvoke(messages)


async def generate_title(
    text: str,
    model: BaseChatModel = chat_model_nano,
) -> str:
    """Generate a title for the given text.

    Never fails: a question is worth answering without a good title. The provider may
    refuse it, for example, and the assistant has its own reply for that.
    """

    messages = [
        SystemMessage(
            content="You are an assistant that generates brief titles for content in its original language."
        ),
        HumanMessage(
            content=(
                f"Generate a brief title (max 50 characters) for the following content:\n\n{text}"
            )
        ),
    ]
    try:
        title = str((await model.ainvoke(messages)).text).strip()
    except Exception as exc:
        # Only the type: the message can quote the text.
        logger.warning("Could not write a title: %s", type(exc).__name__)
        title = ""
    if not title:
        title = " ".join(text.split())
        title = title if len(title) <= 50 else title[:49] + "…"
    return title

from functools import lru_cache
from typing import Optional

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel, Field

from rag_api.config import get_settings

settings = get_settings()


class SummaryWithLanguage(BaseModel):
    """Structured output for generate_summary_with_language."""

    summary: str = Field(description="Brief summary in the content's original language.")
    language: str = Field(description="ISO 639-1 code of the content language (e.g. 'es', 'en').")


# ---------------------------------------------------------------------------
# LLMs and embeddings
# ---------------------------------------------------------------------------

embedding_model = OpenAIEmbeddings(
    base_url=settings.AI_SERVICE_ENDPOINT,
    api_key=settings.AI_SERVICE_API_KEY,
    model=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
)


def create_chat_model(deployment_name: str, **overrides) -> BaseChatModel:
    """Create a chat model instance via LangChain's provider-agnostic factory.

    Public so tests and scripts that need custom knobs (e.g. Ragas requires
    streaming=False) can build a model without importing any vendor package directly.
    """
    kwargs = dict(
        base_url=settings.AI_SERVICE_ENDPOINT,
        api_key=settings.AI_SERVICE_API_KEY,
        max_tokens=None,
        timeout=None,
        max_retries=3,
        streaming=True,
    )
    kwargs.update(overrides)
    return init_chat_model(
        deployment_name,
        model_provider=settings.AI_SERVICE_CHAT_MODEL_PROVIDER,
        **kwargs,
    )


# General tier — RAG generation and tool calling.
chat_model_general = create_chat_model(settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME)

# Mid tier. Falls back to general via Settings validator.
chat_model_mini = create_chat_model(settings.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME)

# Cheapest tier — simple tasks (titles, indexing summaries).
# Falls back mini → general via Settings validator.
chat_model_nano = create_chat_model(settings.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME)


# Eval tier — Ragas metrics and dataset generation.
# Falls back eval → mini → general via Settings validator.
# streaming=False: Ragas expects complete responses.
# Provider-agnostic: uses init_chat_model like all other tiers.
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
    title: Optional[str] = None,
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
    title: Optional[str] = None,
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
    """Generate a title for the given text."""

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
    response = await model.ainvoke(messages)
    return response.content.strip()

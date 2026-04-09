from functools import lru_cache
from typing import Optional

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings

from rag_api.config import get_settings

settings = get_settings()

embedding_model = OpenAIEmbeddings(
    base_url=settings.AI_SERVICE_ENDPOINT,
    api_key=settings.AI_SERVICE_API_KEY,
    model=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
)


def create_chat_model(deployment_name: str, **overrides) -> BaseChatModel:
    """Create a chat model instance via LangChain's provider-agnostic factory.

    Public so tests and scripts that need custom knobs (e.g. Ragas requires
    streaming=False + max_tokens=2048) can build a model without importing
    any vendor package directly.
    """
    kwargs = dict(
        base_url=settings.AI_SERVICE_ENDPOINT,
        api_key=settings.AI_SERVICE_API_KEY,
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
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
chat_model_mini = create_chat_model(
    settings.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME, streaming=False
)

# Cheapest tier — simple tasks (titles, indexing summaries).
# Falls back mini → general via Settings validator.
chat_model_nano = create_chat_model(
    settings.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME, streaming=False
)


# ---------------------------------------------------------------------------
# Ragas-native LLM + embeddings (for evaluation only)
# ---------------------------------------------------------------------------
#
# Defined here so every model instance in the app lives in one place and
# follows the same deployment-name fallback chain as the chat model tiers.
# Imports are lazy so the ragas/openai SDK cost is only paid when eval code
# actually runs — production workers never touch these.


@lru_cache(maxsize=1)
def _get_ragas_openai_client():
    from openai import OpenAI

    return OpenAI(
        base_url=settings.AI_SERVICE_ENDPOINT,
        api_key=settings.AI_SERVICE_API_KEY,
    )


def get_ragas_eval_llm(**model_kwargs):
    """Ragas InstructorBaseRagasLLM for Ragas metrics and TestsetGenerator.

    Uses AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME (eval → mini → general).

    Extra kwargs (temperature, max_tokens, max_retries, top_p, ...) are
    forwarded to ``llm_factory`` and end up in ``InstructorLLM.model_args``,
    which is the only place ``InstructorLLM.generate`` actually reads them.
    Mutating attributes on the returned object post-construction has no
    effect — always pass kwargs here instead.

    With no kwargs, returns a cached singleton.
    """
    if model_kwargs:
        return _build_ragas_eval_llm(**model_kwargs)
    return _cached_ragas_eval_llm()


@lru_cache(maxsize=1)
def _cached_ragas_eval_llm():
    return _build_ragas_eval_llm()


def _build_ragas_eval_llm(**model_kwargs):
    from ragas.llms import llm_factory

    return llm_factory(
        model=settings.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME,
        provider=settings.AI_SERVICE_CHAT_MODEL_PROVIDER,
        client=_get_ragas_openai_client(),
        **model_kwargs,
    )


@lru_cache(maxsize=1)
def get_ragas_eval_embeddings():
    """Ragas-native embeddings wrapper over the project's embedding deployment."""
    from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings

    return RagasOpenAIEmbeddings(
        client=_get_ragas_openai_client(),
        model=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
    )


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


async def generate_title(
    text: str,
    model: BaseChatModel = chat_model_nano,
) -> str:
    """Generate a title for the given text."""

    messages = [
        SystemMessage(
            content="You are an assistant that generates brief titles for content."
        ),
        HumanMessage(
            content=(
                f"Generate a brief title (max 50 characters) for the following content:\n\n{text}"
            )
        ),
    ]
    response = await model.ainvoke(messages)
    return response.content.strip()

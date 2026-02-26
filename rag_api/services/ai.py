from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag_api.config import get_settings

settings = get_settings()

embedding_model = OpenAIEmbeddings(
    base_url=settings.AI_SERVICE_ENDPOINT,
    api_key=settings.AI_SERVICE_API_KEY,
    model=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
    # api_version=settings.AI_SERVICE_EMBEDDING_API_VERSION,
)

chat_model = ChatOpenAI(
    base_url=settings.AI_SERVICE_ENDPOINT,
    api_key=settings.AI_SERVICE_API_KEY,
    model=settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
    # api_version=settings.AI_SERVICE_CHAT_API_VERSION,
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
    streaming=True,
    # model_version=get_settings().AI_SERVICE_CHAT_MODEL_VERSION
)


async def generate_summary(
    text: str,
    title: Optional[str] = None,
    max_length: int = 500,
    model: BaseChatModel = chat_model,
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
    model: BaseChatModel = chat_model,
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

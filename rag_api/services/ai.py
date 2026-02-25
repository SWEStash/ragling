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

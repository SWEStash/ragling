from langchain_openai import AzureChatOpenAI
from langchain_openai import AzureOpenAIEmbeddings

from rag_api.config import get_settings

embedding_model = AzureOpenAIEmbeddings(
    azure_endpoint=get_settings().AI_SERVICE_ENDPOINT,
    azure_deployment=get_settings().AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
    openai_api_version=get_settings().AI_SERVICE_EMBEDDING_API_VERSION,
    openai_api_key=get_settings().AI_SERVICE_API_KEY
)

llm_0718 = AzureChatOpenAI(
    azure_endpoint=get_settings().AI_SERVICE_ENDPOINT,
    openai_api_key=get_settings().AI_SERVICE_API_KEY,
    azure_deployment=get_settings().AI_SERVICE_CHAT_DEPLOYMENT_NAME,
    api_version=get_settings().AI_SERVICE_CHAT_API_VERSION,
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
    streaming=True,
    model_version=get_settings().AI_SERVICE_CHAT_MODEL_VERSION
)
chat_model = llm_0718
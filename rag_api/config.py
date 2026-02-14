from pydantic import Field, AnyHttpUrl, PostgresDsn, field_validator, computed_field
from pydantic_settings import BaseSettings
from typing import List, Union
from functools import lru_cache


class Settings(BaseSettings):
    # BACKEND_CORS_ORIGINS is a JSON-formatted list of origins
    # e.g: '["http://localhost", "http://localhost:4200", "http://localhost:3000"]'
    BACKEND_CORS_ORIGINS: List[AnyHttpUrl] = [
        "http://localhost:3000",
        "http://localhost",
    ]

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> Union[List[str], str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",")]
        elif isinstance(v, (list, str)):
            return v
        raise ValueError(v)

    API_PATH_V1: str = Field("/api/v1")

    # Conexion a la DB del servicio
    POSTGRES_HOST: str = Field("localhost")
    POSTGRES_PORT: str = Field(5432)
    POSTGRES_USER: str = Field("postgres")
    POSTGRES_PASSWORD: str = Field("postgres")
    POSTGRES_DB: str = Field("postgres")

    @computed_field
    @property
    def DATABASE_URI(self) -> PostgresDsn:
        return f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    # AI service config
    AI_SERVICE_API_KEY: str
    AI_SERVICE_ENDPOINT: str
    # AI Chat Completion config
    AI_SERVICE_CHAT_DEPLOYMENT_NAME: str
    AI_SERVICE_CHAT_API_VERSION: str
    AI_SERVICE_CHAT_MODEL_VERSION: str
    AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME: str
    AI_SERVICE_EMBEDDING_API_VERSION: str
    # Langfuse config
    LANGFUSE_PUBLIC_KEY: str
    LANGFUSE_SECRET_KEY: str
    LANGFUSE_HOST: str
    # CMS config
    CMS_URL: str
    CMS_API_TOKEN: str

    # API PORT
    API_PORT: int = Field(8000)

    # API Version
    API_VERSION: str = Field("0.1.0")

    # RAG_TUNING
    RAG_THRESHOLD_SCORE: float = Field(0.5)
    
    # Development mode
    DEVELOPMENT_MODE: int = Field(1)

    class Config:
        case_sensitive = True
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()
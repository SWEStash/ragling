import re
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

from pydantic import (
    AnyUrl,
    Field,
    PostgresDsn,
    TypeAdapter,
    ValidationInfo,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings

from rag_api.version import __version__


class Settings(BaseSettings):
    # API Version
    API_VERSION: str = __version__

    # Development mode
    ENV: str = Field("development")

    @computed_field
    @property
    def IS_PRODUCTION(self) -> bool:
        # Any other name (staging, a typo) gets the production checks.
        return self.ENV not in ("development", "testing")

    # Comma-separated list of allowed CORS origins.
    # e.g: 'http://localhost:3000,http://localhost:3001,https://example.com'
    BACKEND_CORS_ORIGINS: str = ""

    @field_validator("BACKEND_CORS_ORIGINS")
    @classmethod
    def validate_cors_origins(cls, v: str) -> str:
        _url = TypeAdapter(AnyUrl)
        for origin in (o.strip() for o in v.split(",") if o.strip()):
            if origin == "*":
                raise ValueError(
                    "BACKEND_CORS_ORIGINS must not contain '*' — list explicit origins"
                )
            _url.validate_python(origin)
        return v

    @computed_field
    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.BACKEND_CORS_ORIGINS.split(",") if o.strip()]

    # Service database connection
    POSTGRES_HOST: str = Field("localhost")
    POSTGRES_PORT: str = Field("5432")
    POSTGRES_USER: str = Field("postgres")
    POSTGRES_PASSWORD: str
    POSTGRES_DB: str = Field("postgres")

    @computed_field
    @property
    def DATABASE_URI(self) -> PostgresDsn:
        return f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"  # type: ignore[return-value]

    @computed_field
    @property
    def PG_CONNINFO(self) -> str:
        """psycopg connection string for AsyncConnectionPool (no SQLAlchemy driver prefix)."""
        return (
            f"host={self.POSTGRES_HOST} port={self.POSTGRES_PORT} "
            f"dbname={self.POSTGRES_DB} user={self.POSTGRES_USER} "
            f"password={self.POSTGRES_PASSWORD}"
        )

    # Name of the collection used by langchain_postgres to store vectors.
    VECTORSTORE_COLLECTION_NAME: str = Field("rag_documents")

    @field_validator("VECTORSTORE_COLLECTION_NAME")
    def validate_collection_name(cls, v: str) -> str:
        # Allowlist for vector store table names used also in BM25 raw SQL.
        # Validates that the name is a safe SQL identifier before use in FROM clause.
        # _SAFE_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
        # if not self._SAFE_TABLE_NAME_RE.match(table_name):
        #    raise ValueError(f"Unsafe vector store table name: {table_name!r}")
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", v):
            raise ValueError(
                f"Invalid VECTORSTORE_COLLECTION_NAME: {v!r}. Must be a valid SQL identifier."
            )
        return v

    # AI service config
    # Which of these are mandatory depends on the provider (see rag_api/providers).
    AI_SERVICE_API_KEY: str | None = Field(None)
    AI_SERVICE_ENDPOINT: str | None = Field(None)
    # Only for azure_openai.
    AI_SERVICE_API_VERSION: str | None = Field(None)
    # Only for bedrock.
    AI_SERVICE_REGION: str | None = Field(None)
    # AI Chat Completion config
    # openai (also any compatible endpoint), azure_openai, anthropic, google,
    # bedrock, mistral, ollama, or a provider registered by another package.
    AI_SERVICE_CHAT_MODEL_PROVIDER: str = Field("openai")
    # General-tier chat model (RAG generation, tool calling). Required.
    AI_SERVICE_CHAT_DEPLOYMENT_NAME: str
    # Optional mid-tier model. Falls back to general.
    AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME: str | None = Field(None)
    # Optional cheapest tier — used for simple tasks (titles, summaries).
    # Falls back to mini → general.
    AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME: str | None = Field(None)
    # Optional model for evaluation (Ragas metrics + dataset generation).
    # Falls back to mini → general. Lets teams run eval on a different tier
    # than prod without touching eval code.
    AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME: str | None = Field(None)
    # Extra arguments for the provider's chat client, as JSON. For example, models
    # that reason before answering are slower and cost more unless told otherwise:
    # {"reasoning_effort": "low"}
    AI_SERVICE_CHAT_OPTIONS: dict[str, Any] = Field({})
    AI_SERVICE_CHAT_NANO_OPTIONS: dict[str, Any] = Field({})
    AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME: str
    # Embeddings may come from a different provider than chat. Unset values
    # inherit the chat ones only when both use the same provider.
    AI_SERVICE_EMBEDDING_PROVIDER: str | None = Field(None)
    AI_SERVICE_EMBEDDING_API_KEY: str | None = Field(None)
    AI_SERVICE_EMBEDDING_ENDPOINT: str | None = Field(None)
    AI_SERVICE_EMBEDDING_API_VERSION: str | None = Field(None)
    AI_SERVICE_EMBEDDING_REGION: str | None = Field(None)
    # Langfuse config (all optional — NullBackend is used when unset)
    LANGFUSE_PUBLIC_KEY: str | None = Field(None)
    LANGFUSE_SECRET_KEY: str | None = Field(None)
    LANGFUSE_HOST: str | None = Field(None)
    # Optional override for the Langfuse environment tag. When unset, falls
    # back to ENV ("production" / "development"). Used to separate dev / prod /
    # e2e / eval traffic in the Langfuse UI.
    LANGFUSE_TRACING_ENVIRONMENT: str | None = Field(None)

    # Public site where documents can be read (e.g. "https://example.org/library").
    # When set, a document without its own public_url is cited as
    # <PUBLIC_CONTENT_BASE_URL>/<external_id>.
    PUBLIC_CONTENT_BASE_URL: str | None = Field(None)

    # API PORT
    API_PORT: int = Field(8000)

    # Language assumed when it cannot be detected, as an ISO 639-1 code.
    DEFAULT_LANGUAGE: str = Field("en", pattern="^[a-z]{2}$")
    # Languages of scanned text, as Tesseract names joined by "+": "eng+fra".
    OCR_LANGUAGES: str = Field("eng", pattern=r"^\w+(\+\w+)*$")

    # RAG_TUNING
    RAG_THRESHOLD_SCORE: float = Field(0.1)
    RAG_ASSISTANT_NAME: str = Field("Assistant")
    # Name of the Langfuse text prompt used by the router node.
    RAG_ROUTER_PROMPT_NAME: str = Field("rag-router")
    # Name of the Langfuse text prompt for the shared base system prompt
    # (persona, tone, guardrails). Used by respond_casual and generate nodes.
    RAG_BASE_PROMPT_NAME: str = Field("rag-base")
    # Name of the Langfuse text prompt for the context extension
    # (grounding instructions + {{context}} variable). Appended by generate node
    # when retrieval was performed.
    RAG_CONTEXT_PROMPT_NAME: str = Field("rag-generate")
    # Minimum BM25 score for sparse results to participate in RRF.
    # BM25 scores are unnormalized; 0.0 means no filtering (conservative default).
    # Scores depend on how many chunks matched, so no fixed floor fits every query.
    RAG_BM25_MIN_SCORE: float = Field(0.0)
    # Max documents passed to LLM after RRF fusion. Prevents context bloat.
    RAG_FINAL_K: int = Field(20)
    # Number of candidate documents fetched from each retriever (dense + sparse) before RRF fusion.
    RAG_RETRIEVAL_K: int = Field(15)
    # Multiplier applied to RAG_RETRIEVAL_K by the dense retriever before its
    # availability filter runs. The vector search cannot join document_sources,
    # so unavailable content is dropped after the fact; over-fetching keeps
    # the surviving pool at RAG_RETRIEVAL_K instead of shrinking it.
    RAG_DENSE_OVERFETCH: int = Field(3)
    # Max documents kept in the active context pool across conversation turns.
    # LRU by turn, tie-break by RRF score. When None, defaults to 2 * RAG_FINAL_K.
    RAG_ACTIVE_CONTEXT_MAX: int | None = Field(None)

    # Conversation / memory
    # Max recent messages sent to the LLM per turn. 0 = unlimited.
    CONVERSATION_MESSAGE_WINDOW: int = Field(20)

    # Indexing pipeline
    INDEXING_CHUNK_SIZE: int = Field(256)
    INDEXING_CHUNK_OVERLAP: int = Field(30)
    INDEXING_WORKER_POLL_INTERVAL: float = Field(5.0)
    # A job still "processing" after this long is assumed lost to a crash and is
    # picked up again. Keep it above the time your largest document needs.
    INDEXING_JOB_LEASE_MINUTES: int = Field(120, gt=0)
    # Prepend an LLM summary of the source to each chunk before embedding. Improves
    # retrieval for one cheap call per source; turn off for zero LLM indexing cost.
    INDEXING_SUMMARIES_ENABLED: bool = Field(True)
    # Where uploaded files are kept so documents can be re-indexed.
    UPLOAD_DIR: Path = Field(Path("data/uploads"))
    # Dimensions of the active embedding model (text-embedding-3-small = 1536)
    AI_SERVICE_EMBEDDING_DIMENSIONS: int = Field(1536)
    # Minimum total characters for loaded content to be considered non-thin
    INDEXING_MIN_CONTENT_CHARS: int = Field(200)
    # Security limits for document loading
    # In MB. The download cap also applies to each upload request.
    INDEXING_MAX_DOWNLOAD_MB: int = Field(500, gt=0)
    INDEXING_MAX_DECOMPRESSED_MB: int = Field(1024, gt=0)
    # Cap for loaders that must hold the whole download in memory (external web
    # pages and plain-text links).
    INDEXING_MEMORY_LIMIT_MB: int = Field(100, gt=0)
    INDEXING_MAX_ARCHIVE_MEMBERS: int = Field(200)
    INDEXING_ALLOWED_URL_SCHEMES: list[str] = Field(default=["http", "https"])

    # Logging
    LOG_LEVEL: str = Field("INFO")

    # Auth
    OVERRIDE_AUTH_DISABLED: bool | None = Field(default=None)

    @computed_field
    @property
    def INDEXING_MAX_DOWNLOAD_BYTES(self) -> int:
        return self.INDEXING_MAX_DOWNLOAD_MB * 1024 * 1024

    @property
    def INDEXING_MAX_DECOMPRESSED_BYTES(self) -> int:
        return self.INDEXING_MAX_DECOMPRESSED_MB * 1024 * 1024

    @property
    def INDEXING_MEMORY_LIMIT_BYTES(self) -> int:
        return self.INDEXING_MEMORY_LIMIT_MB * 1024 * 1024

    @property
    def AUTH_DISABLED(self) -> bool:
        if hasattr(self, "IS_PRODUCTION") and self.IS_PRODUCTION:
            return False
        value = self.OVERRIDE_AUTH_DISABLED
        if value is None or (isinstance(value, str) and value.lower() in ("", "none")):
            return False
        return value

    # Comma-separated static API keys for machine-to-machine access
    M2M_API_KEYS: str | None = Field(None)

    # How bearer tokens are verified: shared_secret, oidc, or a method registered by
    # another package (see rag_api/auth).
    AUTH_PROVIDER: str = Field("shared_secret")
    # For oidc. The issuer exactly as it appears in the tokens.
    AUTH_OIDC_ISSUER: str | None = Field(None)
    # Comma-separated. Tokens issued for anything else are refused.
    AUTH_OIDC_AUDIENCE: str | None = Field(None)
    # Only when the keys cannot be discovered from the issuer's address.
    AUTH_OIDC_JWKS_URL: str | None = Field(None)
    AUTH_OIDC_USER_CLAIM: str = Field("sub")
    # Tokens with this scope can manage content. Unset: only M2M_API_KEYS can.
    AUTH_CONTENT_SCOPE: str | None = Field(None)

    # For shared_secret: signs HS256 user JWTs, minted by your frontend or gateway
    ASSISTANT_JWT_SECRET: str | None = Field(None)
    # Key for a trusted backend that identifies users itself (X-Service-Key header)
    TRUSTED_SERVICE_KEY: str | None = Field(None)

    # Rate limiting (LLM generation and M2M endpoints only)
    # Set RATE_LIMIT_ENABLED=False to disable globally (e.g. in integration tests).
    # Use RATE_LIMIT_STORAGE_URI=redis://host:6379/0 for multi-worker deployments.
    RATE_LIMIT_ENABLED: bool = Field(True)
    RATE_LIMIT_STORAGE_URI: str = Field("memory://")
    # LLM tier: burst cap (per-minute) + sustained daily cap per user
    RATE_LIMIT_LLM_PER_MINUTE: int = Field(5, gt=0)
    RATE_LIMIT_LLM_PER_DAY: int = Field(50, gt=0)
    # M2M tier: per-minute cap per hashed API key
    RATE_LIMIT_M2M_PER_MINUTE: int = Field(100, gt=0)

    @field_validator(
        "AUTH_PROVIDER",
        "AUTH_OIDC_ISSUER",
        "AUTH_OIDC_AUDIENCE",
        "AUTH_OIDC_JWKS_URL",
        "AUTH_OIDC_USER_CLAIM",
        "AUTH_CONTENT_SCOPE",
        mode="before",
    )
    @classmethod
    def _empty_auth_setting_is_unset(cls, v: Any, info: ValidationInfo) -> Any:
        if isinstance(v, str) and not v.strip():
            return cls.model_fields[info.field_name].default
        return v

    @field_validator("AUTH_CONTENT_SCOPE")
    @classmethod
    def _content_scope_must_be_specific(cls, v: str | None) -> str | None:
        common = {"openid", "profile", "email", "offline_access"}
        if v is not None and (len(v.split()) != 1 or v in common):
            raise ValueError(
                "AUTH_CONTENT_SCOPE must be a single scope that only the clients "
                "managing content have"
            )
        return v

    @model_validator(mode="after")
    def _oidc_settings_need_oidc(self) -> "Settings":
        if self.AUTH_OIDC_ISSUER and self.AUTH_PROVIDER == "shared_secret":
            raise ValueError("AUTH_OIDC_ISSUER is set: add AUTH_PROVIDER=oidc")
        return self

    # ---- Production hardening validators -----------------------------------
    # Trivially-weak secret values that must never appear in production.
    _WEAK_SECRETS: ClassVar[frozenset[str]] = frozenset(
        {"postgres", "password", "changeme", "secret", "admin", ""}
    )
    _MIN_PROD_SECRET_LEN: ClassVar[int] = 16

    @model_validator(mode="after")
    def _validate_production_secrets(self) -> "Settings":
        """Reject weak/default/missing secrets when running in production.

        Bypassed outside production so dev/test environments can use trivial
        values. Checks: POSTGRES_PASSWORD, ASSISTANT_JWT_SECRET, M2M_API_KEYS,
        TRUSTED_SERVICE_KEY.
        """
        if not self.IS_PRODUCTION:
            return self

        errors: list[str] = []

        def _check(name: str, value: str | None, required: bool) -> None:
            if value is None or value == "":
                if required:
                    errors.append(f"{name} must be set in production")
                return
            if value.strip().lower() in self._WEAK_SECRETS:
                errors.append(f"{name} uses a known weak/default value")
            if len(value) < self._MIN_PROD_SECRET_LEN:
                errors.append(
                    f"{name} must be at least {self._MIN_PROD_SECRET_LEN} chars in production"
                )

        _check("POSTGRES_PASSWORD", self.POSTGRES_PASSWORD, required=True)
        _check(
            "ASSISTANT_JWT_SECRET",
            self.ASSISTANT_JWT_SECRET,
            required=self.AUTH_PROVIDER == "shared_secret"
            and not self.TRUSTED_SERVICE_KEY,
        )
        # M2M_API_KEYS is a CSV — check each token individually
        if self.M2M_API_KEYS:
            for token in (t.strip() for t in self.M2M_API_KEYS.split(",") if t.strip()):
                _check("M2M_API_KEYS entry", token, required=True)
        elif not self.AUTH_CONTENT_SCOPE:
            errors.append(
                "M2M_API_KEYS must be set in production, or AUTH_CONTENT_SCOPE"
            )
        # TRUSTED_SERVICE_KEY is optional (only used by trusted backends),
        # but if set, must be strong.
        if self.TRUSTED_SERVICE_KEY is not None:
            _check("TRUSTED_SERVICE_KEY", self.TRUSTED_SERVICE_KEY, required=False)

        if errors:
            raise ValueError("Insecure production config: " + "; ".join(errors))
        return self

    @model_validator(mode="after")
    def _validate_cors_origins_production(self) -> "Settings":
        """In production, every CORS origin must be https."""
        if not self.IS_PRODUCTION:
            return self
        bad = [o for o in self.cors_origins if not o.lower().startswith("https://")]
        if bad:
            raise ValueError(
                f"BACKEND_CORS_ORIGINS must use https in production, got: {bad}"
            )
        return self

    @model_validator(mode="after")
    def _resolve_chat_model_tiers(self) -> "Settings":
        # Fallback chain: mini → general, nano → mini → general, eval → mini → general.
        if self.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME is None:
            self.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME = (
                self.AI_SERVICE_CHAT_DEPLOYMENT_NAME
            )
        if self.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME is None:
            self.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME = (
                self.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME
            )
        if self.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME is None:
            self.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME = (
                self.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME
            )
        return self

    @model_validator(mode="after")
    def _resolve_embedding_provider(self) -> "Settings":
        """Inherit chat credentials, but never send them to a different vendor."""
        if self.AI_SERVICE_EMBEDDING_PROVIDER is None:
            self.AI_SERVICE_EMBEDDING_PROVIDER = self.AI_SERVICE_CHAT_MODEL_PROVIDER
        if self.AI_SERVICE_EMBEDDING_PROVIDER == self.AI_SERVICE_CHAT_MODEL_PROVIDER:
            for name in ("API_KEY", "ENDPOINT", "API_VERSION", "REGION"):
                if getattr(self, f"AI_SERVICE_EMBEDDING_{name}") is None:
                    chat_value = getattr(self, f"AI_SERVICE_{name}")
                    setattr(self, f"AI_SERVICE_EMBEDDING_{name}", chat_value)
        return self

    @model_validator(mode="after")
    def _resolve_langfuse_tracing_env(self) -> "Settings":
        if not self.LANGFUSE_TRACING_ENVIRONMENT:
            self.LANGFUSE_TRACING_ENVIRONMENT = self.ENV
        return self

    class Config:
        case_sensitive = True
        env_file = ".env"
        # .env is shared with Docker Compose and other tools.
        extra = "ignore"
        # Errors go to the log, and the input has the secrets.
        hide_input_in_errors = True


@lru_cache
def get_settings():
    return Settings()  # type: ignore[call-arg]

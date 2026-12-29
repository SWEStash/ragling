import logging
import re
import time
import warnings
from importlib.metadata import version

from fastapi import APIRouter, Depends, FastAPI, Request, status
from sqlalchemy.orm import Session
from starlette.middleware.cors import CORSMiddleware

from rag_api.config import get_settings
from rag_api.dependencies import get_db, lifespan
from rag_api.routers.base import api_router

settings = get_settings()

logging.basicConfig(
    level="INFO" if settings.IS_PRODUCTION else settings.LOG_LEVEL,
    format="%(levelname)-8s %(asctime)s [%(name)s]: %(message)s",
)

_SENSITIVE_HEADER_RE = re.compile(
    r"(authorization|x-api-key|x-service-key|x-user-id)"
    r"\s*[=:]\s*\S+",
    re.IGNORECASE,
)


class _SensitiveHeaderFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _SENSITIVE_HEADER_RE.sub(r"\1: [REDACTED]", message)
        if redacted != message:
            record.msg, record.args = redacted, None
        return True


def redact_credentials() -> None:
    # On the handlers: a logger's own filters skip records from child loggers.
    for handler in logging.getLogger().handlers:
        handler.addFilter(_SensitiveHeaderFilter())


redact_credentials()


def silence_warnings_with_content() -> None:
    """Libraries' warnings that would write passages and answers to the log.

    Both are harmless: vectors can be slightly opposed, and the dense search drops
    those; and Pydantic does not expect the parsed answer that LangChain attaches.
    """
    for message in ("Relevance scores must be", "Pydantic serializer warnings"):
        warnings.filterwarnings("ignore", message=message)


silence_warnings_with_content()

if settings.AUTH_DISABLED:
    logging.getLogger(__name__).critical(
        "================================================================\n"
        "AUTHENTICATION IS DISABLED (OVERRIDE_AUTH_DISABLED=True). All\n"
        "endpoints are unauthenticated. This is only safe in ENV=development.\n"
        "================================================================"
    )

# OpenAPI Specs only in non-production environments
openapi_url = "/openapi.json" if not settings.IS_PRODUCTION else None
redoc_url = "/redoc" if not settings.IS_PRODUCTION else None
docs_url = "/docs" if not settings.IS_PRODUCTION else None

root_router = APIRouter()
app = FastAPI(
    title="Ragling",
    description="Cost-conscious, self-hosted RAG service",
    openapi_url=openapi_url,
    redoc_url=redoc_url,
    docs_url=docs_url,
    version=version("ragling"),  # from pyproject.toml
    lifespan=lifespan,
    license_info={"name": "MIT"},
)


@root_router.get("/", status_code=status.HTTP_200_OK)
def root(
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    return {"service": "OK", "time": time.time()}


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    # The API docs load their scripts from a CDN. They are off in production.
    if request.url.path not in (docs_url, redoc_url):
        response.headers["Content-Security-Policy"] = "default-src 'self'"
    if settings.IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = (
            "max-age=63072000; includeSubDomains"
        )
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS", "DELETE", "PUT"],
    allow_headers=["Authorization", "X-API-KEY", "X-Service-Key", "X-User-Id"],
)

# The version of the addresses, not of Ragling: it only changes if they stop being compatible.
app.include_router(api_router, prefix="/api/v1")
app.include_router(root_router)


if __name__ == "__main__":
    import uvicorn

    logging.info(f"Starting RAG API in {settings.ENV} mode...")
    uvicorn.run(
        "__main__:app",
        host="0.0.0.0",
        port=settings.API_PORT,
        log_level="info" if settings.IS_PRODUCTION else settings.LOG_LEVEL.lower(),
        reload=settings.ENV == "development",
        reload_includes=["**/*.py"] if settings.ENV == "development" else None,
    )

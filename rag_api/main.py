import logging
import re
import time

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
    r"(authorization|x-api-key|x-service-key|x-cms-signature|x-user-id)"
    r"\s*[=:]\s*\S+",
    re.IGNORECASE,
)


class _SensitiveHeaderFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SENSITIVE_HEADER_RE.sub(r"\1: [REDACTED]", record.msg)
        if record.args:
            redacted = []
            for arg in (record.args if isinstance(record.args, tuple) else (record.args,)):
                if isinstance(arg, str):
                    arg = _SENSITIVE_HEADER_RE.sub(r"\1: [REDACTED]", arg)
                redacted.append(arg)
            record.args = tuple(redacted)
        return True


logging.getLogger().addFilter(_SensitiveHeaderFilter())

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
    title="RAG API",
    description="RAG service API backend",
    openapi_url=openapi_url,
    redoc_url=redoc_url,
    docs_url=docs_url,
    version=settings.API_VERSION,
    lifespan=lifespan,
    contact={
        "name": "Mariano Aprea",
        "url": "https://github.com/maprea",
        "email": "26773917+maprea@users.noreply.github.com",
    },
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
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    if settings.IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS", "DELETE", "PUT"],
    allow_headers=["Authorization", "X-API-KEY", "X-Service-Key", "X-User-Id"],
)

# API routes
app.include_router(api_router, prefix=f"/api/v{settings.API_VERSION.split('.')[0]}")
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

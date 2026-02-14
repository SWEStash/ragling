import time
from fastapi import FastAPI, APIRouter, Request, Depends, status
from starlette.middleware.cors import CORSMiddleware
# from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from rag_api.config import get_settings
from rag_api.dependencies import get_db
from rag_api.routers.base import api_router

# OpenAPI Specs solo publicadas en development
openapi_url = "/openapi.json" if get_settings().DEVELOPMENT_MODE == 1 else ""

root_router = APIRouter()
app = FastAPI(
    title="RAG API",
    description="API para el servicio de asistente RAG", 
    openapi_url=openapi_url,
    version=get_settings().API_VERSION,
    contact={
        "name": "Mariano Aprea",
        "url": "https://github.com/maprea",
        "email": "26773917+maprea@users.noreply.github.com",
    },
    # terms_of_service="http://example.com/terms/",
    license_info={
        "name": "MIT"
    },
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

app.add_middleware(
    CORSMiddleware,
    # allow_origins=get_settings().BACKEND_CORS_ORIGINS,
    allow_origins=["*"],    # TODO: Resolver bug de CORS desde el frontend
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "X-API-KEY"]
)
# API routes
app.include_router(api_router, prefix=f"/v{get_settings().API_VERSION.split(".")[0]}")

app.include_router(root_router)

if __name__ == "__main__":
    # Development mode
    import uvicorn

    uvicorn.run("__main__:app", host="0.0.0.0", port=get_settings().API_PORT, log_level="debug", reload=True)
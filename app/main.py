from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.services.knowledge_base import load_knowledge_base
from app.services.retrieval import sync_retrieval_backend


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="An LLM-assisted copilot for explaining cloud security alerts and suggesting remediation.",
)

app.include_router(router, prefix="/api/v1", tags=["copilot"])


@app.on_event("startup")
async def startup_sync() -> None:
    documents = load_knowledge_base()
    await sync_retrieval_backend(documents)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "docs": "/docs",
        "health": "/api/v1/health",
    }

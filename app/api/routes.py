from fastapi import APIRouter

from app.core.config import get_settings
from app.models.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse
from app.services.knowledge_base import load_knowledge_base
from app.services.llm import analyze_signal
from app.services.retrieval import rank_documents


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def healthcheck() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
    )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    documents = load_knowledge_base()
    context_docs = await rank_documents(request.raw_text, documents, request.top_k)
    return await analyze_signal(request, context_docs)

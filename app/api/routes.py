from fastapi import APIRouter, HTTPException

from app.core.config import get_settings
from app.models.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse, RetrievalStatusResponse
from app.services.knowledge_base import load_knowledge_base
from app.services.llm import analyze_signal
from app.services.retrieval import get_retrieval_status, rank_documents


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
    try:
        context_docs = await rank_documents(request.raw_text, documents, request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Retrieval backend unavailable: {exc}") from exc
    return await analyze_signal(request, context_docs)


@router.get("/retrieval/status", response_model=RetrievalStatusResponse)
async def retrieval_status() -> RetrievalStatusResponse:
    documents = load_knowledge_base()
    status = await get_retrieval_status(documents)
    return RetrievalStatusResponse(**status)

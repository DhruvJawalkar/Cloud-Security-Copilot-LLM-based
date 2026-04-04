from enum import Enum

from pydantic import BaseModel, Field


class SignalType(str, Enum):
    alert = "alert"
    log = "log"
    finding = "finding"


class RetrievalDocument(BaseModel):
    id: str
    title: str
    category: str
    summary: str
    indicators: list[str] = Field(default_factory=list)
    remediation: list[str] = Field(default_factory=list)
    severity: str = "medium"
    score: float = 0.0


class AnalyzeRequest(BaseModel):
    signal_type: SignalType = SignalType.alert
    provider: str = Field(default="aws_guardduty")
    title: str | None = None
    raw_text: str = Field(..., min_length=10, description="Raw log line, JSON event, or alert text.")
    top_k: int = Field(default=3, ge=1, le=5)
    include_references: bool = True


class AnalyzeResponse(BaseModel):
    provider: str
    signal_type: SignalType
    summary: str
    explanation: str
    severity: str
    confidence: float = Field(ge=0.0, le=1.0)
    likely_attack_type: str
    remediation: list[str]
    references: list[RetrievalDocument] = Field(default_factory=list)
    llm_mode: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str


class RetrievalStatusResponse(BaseModel):
    vector_store: str
    embedding_provider: str
    embedding_mode: str
    pinecone_configured: bool
    pinecone_index_name: str | None = None
    pinecone_namespace: str | None = None
    knowledge_base_documents: int
    index_ready: bool
    embedding_dimension: int | None = None
    error: str | None = None

from __future__ import annotations

from app.core.config import get_settings
from app.models.schemas import AnalyzeRequest, AnalyzeResponse, RetrievalDocument

try:
    from openai import AsyncOpenAI
except ImportError:  # pragma: no cover
    AsyncOpenAI = None


def build_prompt(request: AnalyzeRequest, context_docs: list[RetrievalDocument]) -> str:
    context = "\n\n".join(
        [
            (
                f"Title: {doc.title}\n"
                f"Category: {doc.category}\n"
                f"Summary: {doc.summary}\n"
                f"Indicators: {', '.join(doc.indicators)}\n"
                f"Remediation: {'; '.join(doc.remediation)}"
            )
            for doc in context_docs
        ]
    )
    return (
        "You are a cloud security copilot. Explain the security signal and recommend practical remediation.\n\n"
        f"Provider: {request.provider}\n"
        f"Signal type: {request.signal_type.value}\n"
        f"Title: {request.title or 'N/A'}\n"
        f"Raw signal:\n{request.raw_text}\n\n"
        f"Retrieved context:\n{context}"
    )


def fallback_analysis(request: AnalyzeRequest, context_docs: list[RetrievalDocument]) -> AnalyzeResponse:
    top_doc = context_docs[0] if context_docs else None
    severity = top_doc.severity if top_doc else "medium"
    likely_attack_type = top_doc.title if top_doc else "Suspicious cloud activity"
    remediation = top_doc.remediation if top_doc else [
        "Validate the source of the activity and confirm whether it was expected.",
        "Rotate or revoke any potentially exposed credentials.",
        "Review IAM permissions and restrict access using least privilege.",
    ]
    explanation = (
        f"This {request.signal_type.value} likely indicates {likely_attack_type.lower()}. "
        f"The signal came from {request.provider} and matched known indicators such as "
        f"{', '.join(top_doc.indicators[:3]) if top_doc else 'anomalous access patterns'}."
    )

    return AnalyzeResponse(
        provider=request.provider,
        signal_type=request.signal_type,
        summary=top_doc.summary if top_doc else "Potential cloud security issue requiring triage.",
        explanation=explanation,
        severity=severity,
        confidence=0.62 if top_doc else 0.4,
        likely_attack_type=likely_attack_type,
        remediation=remediation,
        references=context_docs if request.include_references else [],
        llm_mode="heuristic-fallback",
    )


async def analyze_signal(request: AnalyzeRequest, context_docs: list[RetrievalDocument]) -> AnalyzeResponse:
    settings = get_settings()
    if not settings.openai_api_key or AsyncOpenAI is None:
        return fallback_analysis(request, context_docs)

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    prompt = build_prompt(request, context_docs)
    try:
        response = await client.responses.parse(
            model=settings.openai_model,
            input=prompt,
            text_format=AnalyzeResponse,
        )
    except Exception:
        return fallback_analysis(request, context_docs)

    parsed = response.output_parsed
    if parsed is None:
        return fallback_analysis(request, context_docs)

    parsed.provider = request.provider
    parsed.signal_type = request.signal_type
    parsed.references = context_docs if request.include_references else []
    parsed.llm_mode = f"openai:{settings.openai_model}"
    return parsed

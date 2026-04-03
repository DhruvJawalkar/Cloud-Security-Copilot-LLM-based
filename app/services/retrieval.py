import math
import re
from collections import Counter

from app.models.schemas import RetrievalDocument


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_:\.-]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0

    overlap = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in overlap)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def rank_documents(query: str, documents: list[RetrievalDocument], top_k: int) -> list[RetrievalDocument]:
    query_vector = Counter(tokenize(query))
    scored: list[RetrievalDocument] = []

    for document in documents:
        combined_text = " ".join(
            [
                document.title,
                document.category,
                document.summary,
                " ".join(document.indicators),
                " ".join(document.remediation),
            ]
        )
        score = cosine_similarity(query_vector, Counter(tokenize(combined_text)))
        if score > 0:
            scored.append(document.model_copy(update={"score": round(score, 4)}))

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]

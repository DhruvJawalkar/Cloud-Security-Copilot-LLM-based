from __future__ import annotations

import hashlib
import math
import re

from app.core.config import get_settings
from app.models.schemas import RetrievalDocument

try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from openai import AsyncOpenAI
except ImportError:  # pragma: no cover
    AsyncOpenAI = None


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_:\.-]+")
_INDEX_CACHE: dict[tuple[str, str, str, int], tuple[list[RetrievalDocument], list[list[float]], object | None]] = {}


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def build_document_text(document: RetrievalDocument) -> str:
    return " ".join(
        [
            document.title,
            document.category,
            document.summary,
            " ".join(document.indicators),
            " ".join(document.remediation),
        ]
    )


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def hash_embed(text: str, dimension: int) -> list[float]:
    vector = [0.0] * dimension
    for token in tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimension
        sign = -1.0 if digest[4] % 2 else 1.0
        vector[bucket] += sign
    return normalize_vector(vector)


async def embed_texts(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    if settings.embedding_provider == "openai" and settings.openai_api_key and AsyncOpenAI is not None:
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        response = await client.embeddings.create(
            model=settings.openai_embedding_model,
            input=texts,
        )
        return [normalize_vector(list(item.embedding)) for item in response.data]
    return [hash_embed(text, settings.vector_dimension) for text in texts]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(left_value * right_value for left_value, right_value in zip(left, right))


def build_faiss_index(embeddings: list[list[float]]) -> object | None:
    if faiss is None or np is None or not embeddings:
        return None
    matrix = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(len(embeddings[0]))
    index.add(matrix)
    return index


def cache_key_for_documents(documents: list[RetrievalDocument]) -> tuple[str, str, str, int]:
    settings = get_settings()
    digest_source = "|".join(
        f"{document.id}:{document.title}:{document.summary}:{','.join(document.indicators)}:{','.join(document.remediation)}"
        for document in documents
    )
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()
    return (
        settings.embedding_provider,
        settings.openai_embedding_model,
        settings.vector_store,
        hash((digest, settings.vector_dimension)),
    )


async def get_indexed_knowledge_base(
    documents: list[RetrievalDocument],
) -> tuple[list[RetrievalDocument], list[list[float]], object | None]:
    key = cache_key_for_documents(documents)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    embeddings = await embed_texts([build_document_text(document) for document in documents])
    index = build_faiss_index(embeddings) if get_settings().vector_store == "faiss" else None
    cached_value = (documents, embeddings, index)
    _INDEX_CACHE[key] = cached_value
    return cached_value


async def rank_documents(query: str, documents: list[RetrievalDocument], top_k: int) -> list[RetrievalDocument]:
    indexed_documents, embeddings, index = await get_indexed_knowledge_base(documents)
    query_embedding = (await embed_texts([query]))[0]

    if index is not None and np is not None:
        query_matrix = np.array([query_embedding], dtype="float32")
        scores, indices = index.search(query_matrix, min(top_k, len(indexed_documents)))
        ranked_documents: list[RetrievalDocument] = []
        for score, index_position in zip(scores[0], indices[0]):
            if index_position < 0:
                continue
            ranked_documents.append(
                indexed_documents[index_position].model_copy(update={"score": round(float(score), 4)})
            )
        return ranked_documents

    scored = [
        document.model_copy(update={"score": round(cosine_similarity(query_embedding, embedding), 4)})
        for document, embedding in zip(indexed_documents, embeddings)
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]

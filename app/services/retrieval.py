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

try:
    from pinecone import Pinecone, ServerlessSpec
except ImportError:  # pragma: no cover
    Pinecone = None
    ServerlessSpec = None


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_:\.-]+")
_INDEX_CACHE: dict[tuple[str, str, str, int], tuple[list[RetrievalDocument], list[list[float]], object | None]] = {}
_PINECONE_SYNC_CACHE: set[tuple[str, str, int]] = set()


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


def get_embedding_mode() -> str:
    settings = get_settings()
    if settings.embedding_provider == "openai" and settings.openai_api_key and AsyncOpenAI is not None:
        return f"openai:{settings.openai_embedding_model}"
    if settings.embedding_provider == "openai" and not settings.openai_api_key:
        return "local-fallback-missing-openai-key"
    return f"local-hash:{settings.vector_dimension}"


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(left_value * right_value for left_value, right_value in zip(left, right))


def build_faiss_index(embeddings: list[list[float]]) -> object | None:
    if faiss is None or np is None or not embeddings:
        return None
    matrix = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(len(embeddings[0]))
    index.add(matrix)
    return index


def build_metadata(document: RetrievalDocument) -> dict[str, str]:
    return {
        "title": document.title,
        "category": document.category,
        "summary": document.summary,
        "severity": document.severity,
        "indicators": " || ".join(document.indicators),
        "remediation": " || ".join(document.remediation),
    }


def build_document_map(documents: list[RetrievalDocument]) -> dict[str, RetrievalDocument]:
    return {document.id: document for document in documents}


def get_pinecone_client() -> Pinecone:
    settings = get_settings()
    if Pinecone is None:
        raise RuntimeError("Pinecone SDK is not installed. Install the 'pinecone' package to use VECTOR_STORE=pinecone.")
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required when VECTOR_STORE=pinecone.")
    return Pinecone(api_key=settings.pinecone_api_key)


def get_or_create_pinecone_index(expected_dimension: int) -> object:
    settings = get_settings()
    if not settings.pinecone_index_name:
        raise RuntimeError("PINECONE_INDEX_NAME is required when VECTOR_STORE=pinecone.")

    client = get_pinecone_client()
    if not client.has_index(settings.pinecone_index_name):
        if not settings.pinecone_auto_create_index:
            raise RuntimeError(
                "Pinecone index does not exist. Set PINECONE_AUTO_CREATE_INDEX=true or create the index manually."
            )
        if ServerlessSpec is None:
            raise RuntimeError("Pinecone ServerlessSpec is unavailable in the installed SDK.")
        client.create_index(
            name=settings.pinecone_index_name,
            dimension=expected_dimension,
            metric=settings.pinecone_metric,
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )

    index_description = client.describe_index(settings.pinecone_index_name)
    index_dimension = getattr(index_description, "dimension", None)
    if index_dimension is not None and int(index_dimension) != expected_dimension:
        raise RuntimeError(
            f"Pinecone index dimension {index_dimension} does not match embedding dimension {expected_dimension}. "
            "Update the index or switch the embedding configuration so they match."
        )
    return client.Index(host=index_description.host)


async def ensure_pinecone_documents(
    documents: list[RetrievalDocument],
    embeddings: list[list[float]],
) -> tuple[object, dict[str, RetrievalDocument]]:
    settings = get_settings()
    if not embeddings:
        raise RuntimeError("No embeddings were generated for Pinecone synchronization.")
    embedding_dimension = len(embeddings[0])
    index = get_or_create_pinecone_index(embedding_dimension)
    document_map = build_document_map(documents)
    sync_key = (
        settings.pinecone_index_name or "",
        settings.pinecone_namespace,
        cache_key_for_documents(documents)[-1],
    )
    if sync_key not in _PINECONE_SYNC_CACHE:
        vectors = [
            {
                "id": document.id,
                "values": embedding,
                "metadata": build_metadata(document),
            }
            for document, embedding in zip(documents, embeddings)
        ]
        index.upsert(vectors=vectors, namespace=settings.pinecone_namespace, show_progress=False)
        _PINECONE_SYNC_CACHE.add(sync_key)
    return index, document_map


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


async def sync_retrieval_backend(documents: list[RetrievalDocument]) -> dict[str, object]:
    settings = get_settings()
    indexed_documents, embeddings, index = await get_indexed_knowledge_base(documents)
    embedding_dimension = len(embeddings[0]) if embeddings else 0
    if settings.vector_store == "pinecone":
        pinecone_index, _ = await ensure_pinecone_documents(indexed_documents, embeddings)
        return {
            "vector_store": "pinecone",
            "index_ready": pinecone_index is not None,
            "document_count": len(indexed_documents),
            "embedding_dimension": embedding_dimension,
        }

    return {
        "vector_store": "faiss" if index is not None else "python",
        "index_ready": index is not None,
        "document_count": len(indexed_documents),
        "embedding_dimension": embedding_dimension,
    }


async def get_retrieval_status(documents: list[RetrievalDocument]) -> dict[str, object]:
    settings = get_settings()
    status = {
        "vector_store": settings.vector_store,
        "embedding_provider": settings.embedding_provider,
        "embedding_mode": get_embedding_mode(),
        "pinecone_configured": bool(settings.pinecone_api_key and settings.pinecone_index_name),
        "pinecone_index_name": settings.pinecone_index_name,
        "pinecone_namespace": settings.pinecone_namespace if settings.vector_store == "pinecone" else None,
        "knowledge_base_documents": len(documents),
        "index_ready": False,
        "embedding_dimension": None,
        "error": None,
    }

    try:
        sync_status = await sync_retrieval_backend(documents)
        status["index_ready"] = bool(sync_status["index_ready"])
        status["embedding_dimension"] = sync_status.get("embedding_dimension")
    except Exception as exc:
        status["index_ready"] = False
        status["error"] = str(exc)

    return status


async def rank_documents(query: str, documents: list[RetrievalDocument], top_k: int) -> list[RetrievalDocument]:
    settings = get_settings()
    indexed_documents, embeddings, index = await get_indexed_knowledge_base(documents)
    query_embedding = (await embed_texts([query]))[0]

    if settings.vector_store == "pinecone":
        pinecone_index, document_map = await ensure_pinecone_documents(indexed_documents, embeddings)
        results = pinecone_index.query(
            vector=query_embedding,
            top_k=min(top_k, len(indexed_documents)),
            namespace=settings.pinecone_namespace,
            include_metadata=True,
        )
        ranked_documents: list[RetrievalDocument] = []
        for match in results.matches:
            document_id = getattr(match, "id", None)
            if document_id is None or document_id not in document_map:
                continue
            ranked_documents.append(
                document_map[document_id].model_copy(update={"score": round(float(match.score or 0.0), 4)})
            )
        return ranked_documents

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

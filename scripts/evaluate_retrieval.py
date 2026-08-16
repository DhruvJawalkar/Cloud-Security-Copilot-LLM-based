import asyncio
import argparse
import json
import os
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.core.config import get_settings
from app.services.knowledge_base import load_knowledge_base
from app.services.retrieval import get_embedding_mode, rank_documents

DATASET_PATH = BASE_DIR / "data" / "retrieval_eval_dataset.json"


def load_eval_dataset() -> list[dict]:
    with DATASET_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def reciprocal_rank(expected_ids: set[str], ranked_ids: list[str]) -> float:
    for index, document_id in enumerate(ranked_ids, start=1):
        if document_id in expected_ids:
            return 1.0 / index
    return 0.0


def hit_at_k(expected_ids: set[str], ranked_ids: list[str], k: int) -> float:
    top_ids = set(ranked_ids[:k])
    return 1.0 if expected_ids & top_ids else 0.0


async def evaluate() -> dict:
    dataset = load_eval_dataset()
    documents = load_knowledge_base()
    per_query: list[dict] = []

    recall_at_1_total = 0.0
    recall_at_3_total = 0.0
    mrr_total = 0.0

    for example in dataset:
        ranked_documents = await rank_documents(example["query"], documents, top_k=3)
        ranked_ids = [document.id for document in ranked_documents]
        expected_ids = set(example["expected_document_ids"])

        recall_at_1 = hit_at_k(expected_ids, ranked_ids, 1)
        recall_at_3 = hit_at_k(expected_ids, ranked_ids, 3)
        rr = reciprocal_rank(expected_ids, ranked_ids)

        recall_at_1_total += recall_at_1
        recall_at_3_total += recall_at_3
        mrr_total += rr

        per_query.append(
            {
                "id": example["id"],
                "query": example["query"],
                "expected_document_ids": example["expected_document_ids"],
                "retrieved_document_ids": ranked_ids,
                "top_score": ranked_documents[0].score if ranked_documents else None,
                "recall_at_1": recall_at_1,
                "recall_at_3": recall_at_3,
                "reciprocal_rank": round(rr, 4),
            }
        )

    total = len(dataset)
    return {
        "embedding_mode": get_embedding_mode(),
        "dataset_size": total,
        "metrics": {
            "recall_at_1": round(recall_at_1_total / total, 4),
            "recall_at_3": round(recall_at_3_total / total, 4),
            "hit_rate_at_3": round(recall_at_3_total / total, 4),
            "mrr": round(mrr_total / total, 4),
        },
        "per_query": per_query,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality for Cloud Security Copilot.")
    parser.add_argument(
        "--vector-store",
        default="faiss",
        choices=["faiss", "pinecone"],
        help="Retriever backend to evaluate. Defaults to offline FAISS mode.",
    )
    parser.add_argument(
        "--embedding-provider",
        default="local",
        choices=["local", "openai"],
        help="Embedding provider to evaluate. Defaults to deterministic local embeddings.",
    )
    parser.add_argument(
        "--vector-dimension",
        type=int,
        default=512,
        help="Vector dimension for local-hash embeddings. Defaults to 512.",
    )
    return parser.parse_args()


def configure_eval_environment(args: argparse.Namespace) -> None:
    os.environ["VECTOR_STORE"] = args.vector_store
    os.environ["EMBEDDING_PROVIDER"] = args.embedding_provider
    os.environ["VECTOR_DIMENSION"] = str(args.vector_dimension)
    if args.embedding_provider == "local":
        os.environ.pop("OPENAI_API_KEY", None)
    get_settings.cache_clear()
    load_knowledge_base.cache_clear()


def main() -> None:
    args = parse_args()
    configure_eval_environment(args)
    results = asyncio.run(evaluate())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

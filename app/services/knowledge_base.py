import json
from functools import lru_cache

from app.core.config import get_settings
from app.models.schemas import RetrievalDocument


@lru_cache
def load_knowledge_base() -> list[RetrievalDocument]:
    settings = get_settings()
    with settings.knowledge_base_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return [RetrievalDocument(**item) for item in payload]


from functools import lru_cache

from qdrant_client import QdrantClient

from src.config import get_settings


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()

    # Use embedded in-memory Qdrant for cloud deployment.
    if settings.qdrant_url == ":memory:":
        return QdrantClient(location=":memory:")

    # Use the existing Qdrant server for local development.
    return QdrantClient(url=settings.qdrant_url)

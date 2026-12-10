from qdrant_client.models import Distance, VectorParams

from src.config import get_settings
from src.vectorstore.client import get_qdrant_client


def ensure_collection() -> None:
    settings = get_settings()
    client = get_qdrant_client()

    collection_name = settings.qdrant_collection

    # Check whether the collection already exists.
    if client.collection_exists(collection_name):
        collection_info = client.get_collection(collection_name)

        vector_config = collection_info.config.params.vectors

        if vector_config.size != settings.embedding_dimension:
            raise ValueError(
                f"Collection has vector size {vector_config.size}, "
                f"but expected {settings.embedding_dimension}."
            )

        if vector_config.distance != Distance.COSINE:
            raise ValueError(
                "Collection exists with an unexpected distance metric."
            )

        return

    # Create a new collection.
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=settings.embedding_dimension,
            distance=Distance.COSINE,
        ),
    )
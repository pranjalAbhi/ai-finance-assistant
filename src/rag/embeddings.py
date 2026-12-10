from functools import lru_cache

from fastembed import TextEmbedding

from src.config import get_settings


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    settings = get_settings()

    return TextEmbedding(
        model_name=settings.embedding_model
    )


def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    model = get_embedding_model()

    embeddings = model.passage_embed(texts)

    return [vector.tolist() for vector in embeddings]


def embed_query(query: str) -> list[float]:
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    embedding = next(model.query_embed(query))

    return embedding.tolist()
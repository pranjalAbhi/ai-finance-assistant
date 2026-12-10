
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
)

from src.config import get_settings
from src.rag.embeddings import embed_query
from src.vectorstore.client import get_qdrant_client


def search_knowledge(
    query: str,
    limit: int = 5,
    min_score: float = 0.55,
    category: str | None = None,
    jurisdiction: str | None = None,
) -> list:

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if not 0 <= min_score <= 1:
        raise ValueError("Minimum score must be between 0 and 1.")

    settings = get_settings()
    client = get_qdrant_client()

    query_vector = embed_query(query)

    conditions = []

    if category:
        conditions.append(
            FieldCondition(
                key="category",
                match=MatchValue(value=category.lower()),
            )
        )

    if jurisdiction:
        conditions.append(
            FieldCondition(
                key="jurisdiction",
                match=MatchValue(value=jurisdiction.upper()),
            )
        )

    query_filter = (
        Filter(must=conditions)
        if conditions
        else None
    )

    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    return [
        point
        for point in response.points
        if point.score >= min_score
    ]

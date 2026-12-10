
from typing import NotRequired, TypedDict
from uuid import NAMESPACE_URL, uuid5

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
)

from src.config import get_settings
from src.rag.embeddings import embed_documents
from src.vectorstore.client import get_qdrant_client


class KnowledgeChunk(TypedDict):
    document_id: str
    chunk_index: int
    text: str
    title: str
    source: str
    category: str
    jurisdiction: NotRequired[str]
    publisher: NotRequired[str]
    publication_date: NotRequired[str | None]
    last_verified: NotRequired[str | None]



def index_documents(documents: list[KnowledgeChunk]) -> int:
    if not documents:
        return 0

    # Validate before generating embeddings or modifying Qdrant.
    seen_chunks = set()

    for document in documents:
        if not document["text"].strip():
            raise ValueError("Document text cannot be empty.")

        key = (document["document_id"], document["chunk_index"])

        if key in seen_chunks:
            raise ValueError(f"Duplicate document chunk: {key}")

        seen_chunks.add(key)

    settings = get_settings()
    client = get_qdrant_client()

    batch_size = 8
    new_ids_by_document: dict[str, set[str]] = {}

    # Embed and index small batches to limit memory usage.
    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]
        texts = [document["text"] for document in batch]
        vectors = embed_documents(texts)

        points = []

        for document, vector in zip(batch, vectors, strict=True):
            document_id = document["document_id"]

            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{document_id}:{document['chunk_index']}",
                )
            )

            new_ids_by_document.setdefault(document_id, set()).add(point_id)

            payload = {
                "document_id": document_id,
                "chunk_index": document["chunk_index"],
                "text": document["text"],
                "title": document["title"],
                "source": document["source"],
                "category": document["category"].strip().lower(),
                "publisher": document.get("publisher", ""),
                "publication_date": document.get("publication_date"),
                "last_verified": document.get("last_verified"),
                "jurisdiction": (
                    document["jurisdiction"].strip().upper()
                    if document.get("jurisdiction")
                    else None
                ),
            }

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        client.upsert(
            collection_name=settings.qdrant_collection,
            points=points,
            wait=True,
        )

    # Remove obsolete chunks for successfully indexed documents.
    for document_id, new_ids in new_ids_by_document.items():
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        )

        obsolete_ids = []
        offset = None

        while True:
            old_points, next_offset = client.scroll(
                collection_name=settings.qdrant_collection,
                scroll_filter=query_filter,
                limit=500,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )

            obsolete_ids.extend(
                point.id
                for point in old_points
                if str(point.id) not in new_ids
            )

            if next_offset is None:
                break

            offset = next_offset

        if obsolete_ids:
            client.delete(
                collection_name=settings.qdrant_collection,
                points_selector=PointIdsList(points=obsolete_ids),
                wait=True,
            )

    return len(documents)

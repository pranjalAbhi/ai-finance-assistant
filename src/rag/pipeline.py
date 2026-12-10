
import json
from pathlib import Path

from src.rag.loaders import load_documents
from src.rag.chunking import split_text
from src.rag.ingestion import index_documents
from src.vectorstore.collections import ensure_collection


def ingest_knowledge_base(
    directory: str | Path = "data/knowledge_base",
    default_jurisdiction: str = "IN",
) -> dict:
    root = Path(directory).resolve()

    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")

    manifest_path = root / "manifest.json"

    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

    documents = load_documents(root)
    chunks = []

    for document in documents:
        document_path = Path(document["source"]).resolve()
        relative_path = document_path.relative_to(root).as_posix()

        metadata = manifest.get(relative_path, {})

        category = metadata.get(
            "category",
            document_path.parent.name,
        ).strip().lower()

        if not category:
            raise ValueError(f"Missing category: {relative_path}")

        document_id = relative_path
        jurisdiction = metadata.get(
            "jurisdiction",
            default_jurisdiction,
        )

        for index, text in enumerate(split_text(document["text"])):
            chunk = {
                "document_id": document_id,
                "chunk_index": index,
                "text": text,
                "title": metadata.get("title", document["title"]),
                "source": metadata.get("source_url", document["source"]),
                "category": category,
                "publisher": metadata.get("publisher", ""),
                "publication_date": metadata.get("publication_date"),
                "last_verified": metadata.get("last_verified"),
            }

            if jurisdiction:
                chunk["jurisdiction"] = jurisdiction.strip().upper()

            chunks.append(chunk)

    if not chunks:
        return {
            "documents_loaded": len(documents),
            "chunks_created": 0,
            "chunks_indexed": 0,
        }

    ensure_collection()
    indexed_count = index_documents(chunks)

    return {
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "chunks_indexed": indexed_count,
    }


def ingest_directory(
    directory: str | Path,
    category: str,
    jurisdiction: str | None = None,
) -> dict:
    root = Path(directory).resolve()

    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")

    documents = load_documents(root)
    chunks = []

    for document in documents:
        relative_path = Path(document["source"]).resolve().relative_to(root).as_posix()

        for index, text in enumerate(split_text(document["text"])):
            chunks.append({
                "document_id": relative_path,
                "chunk_index": index,
                "text": text,
                "title": document["title"],
                "source": document["source"],
                "category": category.strip().lower(),
                **({"jurisdiction": jurisdiction.upper()} if jurisdiction else {}),
            })

    if not chunks:
        return {
            "documents_loaded": len(documents),
            "chunks_created": 0,
            "chunks_indexed": 0,
        }

    ensure_collection()
    indexed_count = index_documents(chunks)

    return {
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "chunks_indexed": indexed_count,
    }

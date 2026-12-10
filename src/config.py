
from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str

    qdrant_url: str
    qdrant_collection: str

    embedding_model: str
    embedding_dimension: int


def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    required_variables = [
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "QDRANT_URL",
        "QDRANT_COLLECTION",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSION",
    ]

    missing = [
        variable
        for variable in required_variables
        if not os.getenv(variable)
    ]

    if missing:
        raise RuntimeError(
            f"Missing environment variables: {', '.join(missing)}"
        )

    try:
        embedding_dimension = int(
            os.environ["EMBEDDING_DIMENSION"]
        )
    except ValueError as exc:
        raise RuntimeError(
            "EMBEDDING_DIMENSION must be an integer."
        ) from exc

    if embedding_dimension <= 0:
        raise RuntimeError(
            "EMBEDDING_DIMENSION must be greater than zero."
        )

    return Settings(
        openai_api_key=os.environ["OPENAI_API_KEY"],
        openai_model=os.environ["OPENAI_MODEL"],
        qdrant_url=os.environ["QDRANT_URL"],
        qdrant_collection=os.environ["QDRANT_COLLECTION"],
        embedding_model=os.environ["EMBEDDING_MODEL"],
        embedding_dimension=embedding_dimension,
    )

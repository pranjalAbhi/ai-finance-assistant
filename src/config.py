
from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str
    qdrant_url: str
    qdrant_collection: str
    embedding_model: str
    embedding_dimension: int



def _get_config_value(name: str) -> str | None:
    # Prefer Streamlit Cloud Secrets when running in Streamlit.
    try:
        import streamlit as st
        value = st.secrets.get(name)
        if value is not None:
            return str(value)
    except StreamlitSecretNotFoundError:
        pass

    # Fall back to environment variables for local development.
    return os.getenv(name)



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

    values = {
        name: _get_config_value(name)
        for name in required_variables
    }

    missing = [
        name for name, value in values.items()
        if not value
    ]

    if missing:
        raise RuntimeError(
            f"Missing configuration values: {', '.join(missing)}"
        )

    try:
        embedding_dimension = int(values["EMBEDDING_DIMENSION"])
    except ValueError as exc:
        raise RuntimeError(
            "EMBEDDING_DIMENSION must be an integer."
        ) from exc

    if embedding_dimension <= 0:
        raise RuntimeError(
            "EMBEDDING_DIMENSION must be greater than zero."
        )

    return Settings(
        openai_api_key=values["OPENAI_API_KEY"],
        openai_model=values["OPENAI_MODEL"],
        qdrant_url=values["QDRANT_URL"],
        qdrant_collection=values["QDRANT_COLLECTION"],
        embedding_model=values["EMBEDDING_MODEL"],
        embedding_dimension=embedding_dimension,
    )

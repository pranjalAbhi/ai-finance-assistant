
from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """
    Return the shared Gemini model instance.

    All agents, the router and synthesizer use this client.
    """

    settings = get_settings()

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.google_api_key,
        request_timeout=60,
        retries=6,
    )

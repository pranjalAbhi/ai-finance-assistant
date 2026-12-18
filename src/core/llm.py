
from functools import lru_cache

from langchain_xai import ChatXAI

from src.config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> ChatXAI:
    """
    Return the shared Grok model instance.

    All agents, the router and synthesizer use this client.
    """

    settings = get_settings()

    return ChatXAI(
        model=settings.grok_model,
        api_key=settings.xai_api_key,
        timeout=60,
        max_retries=6,
    )

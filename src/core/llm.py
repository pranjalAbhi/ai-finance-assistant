
from functools import lru_cache

from langchain_openai import ChatOpenAI

from src.config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """
    Return the shared GPT-5.2 model instance.

    All agents, the router and synthesizer use this client.
    """

    settings = get_settings()

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        timeout=60,
        max_retries=2,
    )

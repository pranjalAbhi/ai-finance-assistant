from types import SimpleNamespace

import src.config as config
import src.core.llm as llm


def test_get_settings_uses_google_model_configuration(monkeypatch):
    values = {
        "GOOGLE_API_KEY": "test-google-key",
        "GEMINI_MODEL": "gemini-3.8-flash",
        "QDRANT_URL": ":memory:",
        "QDRANT_COLLECTION": "financial_knowledge",
        "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
        "EMBEDDING_DIMENSION": "384",
    }
    monkeypatch.setattr(config, "_get_config_value", values.get)

    settings = config.get_settings()

    assert settings.google_api_key == "test-google-key"
    assert settings.gemini_model == "gemini-3.8-flash"


def test_get_llm_uses_google_generative_ai(monkeypatch):
    settings = SimpleNamespace(
        google_api_key="test-google-key",
        gemini_model="gemini-3.8-flash",
    )
    arguments = {}

    def fake_chat_google_generative_ai(**kwargs):
        arguments.update(kwargs)
        return object()

    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    monkeypatch.setattr(
        llm,
        "ChatGoogleGenerativeAI",
        fake_chat_google_generative_ai,
    )
    llm.get_llm.cache_clear()

    try:
        llm.get_llm()
    finally:
        llm.get_llm.cache_clear()

    assert arguments == {
        "model": "gemini-3.8-flash",
        "api_key": "test-google-key",
        "request_timeout": 60,
        "retries": 2,
    }

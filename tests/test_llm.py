from types import SimpleNamespace

import src.config as config
import src.core.llm as llm
from src.workflow.nodes import RouteDecision


def test_route_decision_schema_requires_all_fields_and_forbids_extras():
    schema = RouteDecision.model_json_schema()

    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False


def test_get_settings_uses_xai_model_configuration(monkeypatch):
    values = {
        "XAI_API_KEY": "test-xai-key",
        "GROK_MODEL": "grok-4.7",
        "QDRANT_URL": ":memory:",
        "QDRANT_COLLECTION": "financial_knowledge",
        "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
        "EMBEDDING_DIMENSION": "384",
    }
    monkeypatch.setattr(config, "_get_config_value", values.get)

    settings = config.get_settings()

    assert settings.xai_api_key == "test-xai-key"
    assert settings.grok_model == "grok-4.7"


def test_get_llm_uses_grok(monkeypatch):
    settings = SimpleNamespace(
        xai_api_key="test-xai-key",
        grok_model="grok-4.7",
    )
    arguments = {}

    def fake_chat_xai(**kwargs):
        arguments.update(kwargs)
        return object()

    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    monkeypatch.setattr(
        llm,
        "ChatXAI",
        fake_chat_xai,
    )
    llm.get_llm.cache_clear()

    try:
        llm.get_llm()
    finally:
        llm.get_llm.cache_clear()

    assert arguments == {
        "model": "grok-4.7",
        "api_key": "test-xai-key",
        "timeout": 60,
        "max_retries": 6,
    }

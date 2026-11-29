import pytest

from rag_agent_app.config import AppConfig
from rag_agent_app.providers import LocalHashEmbeddings, build_chat_model, build_embeddings
from rag_agent_app import safe_external_text
from rag_agent_app.diagnostics import ConfigError, describe_key, sanitize_key


def test_config_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "unknown")
    with pytest.raises(ValueError, match="AI_PROVIDER"):
        AppConfig.from_env()


def test_provider_defaults_to_available_key(monkeypatch):
    for name in (
        "AI_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    config = AppConfig.from_env()
    assert config.provider == "openrouter"
    assert config.chat_model == "openrouter/free"


def test_gemini_key_wins_over_openrouter_when_unconfigured(monkeypatch):
    for name in ("AI_PROVIDER", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "1" * 30)
    assert AppConfig.from_env().provider == "gemini"


def test_openrouter_free_router_config(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")

    config = AppConfig.from_env()

    assert config.provider == "openrouter"
    assert config.chat_model == "openrouter/free"


def test_embeddings_default_to_local_without_keys(monkeypatch):
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "EMBEDDING_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    config = AppConfig.from_env()
    assert config.embedding_provider == "local"
    assert isinstance(build_embeddings(config), LocalHashEmbeddings)


def test_missing_embedding_key_falls_back_to_local():
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key=None,
    )
    assert isinstance(build_embeddings(config), LocalHashEmbeddings)


def test_local_embeddings_are_deterministic():
    embeddings = LocalHashEmbeddings()
    first = embeddings.embed_query("coastal weather notes")
    again = embeddings.embed_query("coastal weather notes")
    documents = embeddings.embed_documents(["coastal weather", "unrelated"])
    assert len(first) == embeddings.dimensions
    assert first == again
    assert len(documents) == 2
    assert all(len(vector) == embeddings.dimensions for vector in documents)


def test_openrouter_chat_model_receives_api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    config = AppConfig(
        provider="openrouter",
        chat_model="openrouter/free",
        embedding_provider="gemini",
        tavily_key=None,
        openrouter_key="sk-or-test-key",
    )

    model = build_chat_model(config)

    assert model.openai_api_key.get_secret_value() == "sk-or-test-key"


def test_smart_punctuation_is_normalized():
    assert safe_external_text("The user\u2019s plan \u2014 it\u2019s ready") == "The user's plan - it's ready"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  sk-or-test123  ", "sk-or-test123"),
        ('"sk-or-test123"', "sk-or-test123"),
        ("Bearer sk-or-test123", "sk-or-test123"),
    ],
)
def test_sanitize_key(raw, expected):
    assert sanitize_key(raw) == expected


def test_sanitize_key_rejects_internal_whitespace():
    with pytest.raises(ConfigError):
        sanitize_key("sk-or-test key")


def test_describe_key_never_returns_key_characters():
    details = describe_key("sk-or-secret-value")
    assert details["present"] is True
    assert "secret" not in str(details)

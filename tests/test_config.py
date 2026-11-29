from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
from langchain_core.embeddings import Embeddings

from rag_agent_app import safe_external_text
from rag_agent_app import providers
from rag_agent_app.config import AppConfig
from rag_agent_app.diagnostics import ConfigError, describe_key, sanitize_key
from rag_agent_app.providers import (
    EMBEDDING_MODELS,
    EmbeddingBundle,
    EmbeddingSpec,
    FastEmbedEmbeddings,
    build_chat_model,
    resolve_embeddings,
)


class FakeEmbeddings(Embeddings):
    def __init__(self, vector: list[float] | None = None, error: Exception | None = None):
        self.vector = vector or [0.1, 0.2, 0.3]
        self.error = error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.error:
            raise self.error
        return [list(self.vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.error:
            raise self.error
        return list(self.vector)


class FakeTextEmbedding:
    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name

    def embed(self, texts):
        return [[0.1] * 384 for _ in texts]


def _patch_fastembed(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "fastembed", SimpleNamespace(TextEmbedding=FakeTextEmbedding)
    )


def _gemini_config() -> AppConfig:
    return AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="AIza" + "9" * 30,
    )


@pytest.fixture(autouse=True)
def fresh_embedding_state(monkeypatch):
    monkeypatch.setattr(providers, "_PROBE_FAILURES", {})
    monkeypatch.setattr(providers, "_FALLBACK_NOTICE_SHOWN", False)
    monkeypatch.setattr(providers, "_LOCAL_NOTICE_SHOWN", False)


def test_config_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "unknown")
    with pytest.raises(ValueError, match="AI_PROVIDER"):
        AppConfig.from_env()


def test_config_rejects_unknown_embedding_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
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
    monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")

    config = AppConfig.from_env()

    assert config.provider == "openrouter"
    assert config.chat_model == "openrouter/free"
    assert config.embedding_provider == "auto"


def test_embeddings_default_to_auto_without_keys(monkeypatch):
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "EMBEDDING_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    assert AppConfig.from_env().embedding_provider == "auto"


def test_env_backend_local_takes_precedence(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_BACKEND", "local")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    assert AppConfig.from_env().embedding_provider == "local"


def test_env_backend_local_skips_remote_probe(monkeypatch):
    config = _gemini_config()
    local = FakeEmbeddings([0.1, 0.2])
    probed = []

    def fake_build(selected, notice=None):
        if selected.embedding_provider != "local":
            probed.append(selected.embedding_provider)
        return local

    monkeypatch.setenv("EMBEDDINGS_BACKEND", "local")
    monkeypatch.setattr(providers, "build_embeddings", fake_build)

    bundle = resolve_embeddings(config, requested="gemini")

    assert probed == []
    assert bundle.embeddings is local
    assert bundle.spec.backend == "local"


def test_gemini_probe_failure_is_cached_and_notices_once(monkeypatch):
    config = _gemini_config()
    local = FakeEmbeddings([0.1, 0.2])
    probes = []

    def fake_build(selected, notice=None):
        if selected.embedding_provider == "gemini":
            probes.append("gemini")
            return FakeEmbeddings(error=RuntimeError("429 quota exceeded"))
        return local

    monkeypatch.setattr(providers, "build_embeddings", fake_build)
    notices: list[str] = []

    first = resolve_embeddings(config, notice=notices.append)
    second = resolve_embeddings(config, notice=notices.append)

    assert probes == ["gemini"]
    assert first.spec.backend == second.spec.backend == "local"
    assert len(notices) == 1
    assert "429" in notices[0]


def test_explicit_embedding_key_is_required(monkeypatch):
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key=None,
    )
    monkeypatch.setattr(providers, "build_embeddings", lambda *args, **kwargs: None)
    with pytest.raises(ConfigError, match="Gemini API key is required"):
        resolve_embeddings(config)
    with pytest.raises(ConfigError, match="OpenAI API key is required"):
        resolve_embeddings(
            AppConfig(
                provider="openai",
                chat_model="gpt-4o-mini",
                embedding_provider="openai",
                tavily_key=None,
                openai_key=None,
            )
        )


@pytest.mark.parametrize("status", ["403", "404", "429"])
def test_gemini_unavailable_falls_back_to_local_without_printing_key(monkeypatch, status):
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="AIza" + "9" * 30,
    )
    local = FakeEmbeddings([0.4, 0.5, 0.6, 0.7])
    local_bundle = EmbeddingBundle(
        local,
        EmbeddingSpec("local", EMBEDDING_MODELS["local"], 4),
    )
    monkeypatch.setattr(
        providers,
        "build_embeddings",
        lambda selected, notice=None: FakeEmbeddings(
            error=RuntimeError(
                f"{status} user sk-or-secret-value lacks embedding access"
            )
        ),
    )
    monkeypatch.setattr(providers, "_local_bundle", lambda selected, notice=None: local_bundle)
    notices: list[str] = []

    bundle = resolve_embeddings(config, notice=notices.append)

    assert bundle.spec.backend == "local"
    assert bundle.spec.dimension == 4
    assert status in " ".join(notices)
    assert "secret-value" not in " ".join(notices)


def test_local_spec_is_reported_without_instantiating_model(monkeypatch):
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="local",
        tavily_key=None,
    )
    local = FakeEmbeddings([0.1, 0.2])
    monkeypatch.setattr(providers, "build_embeddings", lambda *args, **kwargs: local)

    bundle = resolve_embeddings(config)

    assert bundle.embeddings is local
    assert bundle.spec == EmbeddingSpec("local", EMBEDDING_MODELS["local"], 384)


def test_download_notice_is_printed_once_on_cache_miss(monkeypatch):
    _patch_fastembed(monkeypatch)
    monkeypatch.setattr(providers, "_local_model_is_cached", lambda name: False)
    notices: list[str] = []

    first = FastEmbedEmbeddings(notice=notices.append)
    second = FastEmbedEmbeddings(notice=notices.append)

    assert len(notices) == 1
    assert "Downloading local embedding model" in notices[0]
    assert first.dimension == second.dimension == 384


def test_cached_model_does_not_print_download_notice(monkeypatch):
    _patch_fastembed(monkeypatch)
    monkeypatch.setattr(providers, "_local_model_is_cached", lambda name: True)
    notices: list[str] = []

    FastEmbedEmbeddings(notice=notices.append)

    assert notices == []


def test_cache_detection_requires_model_files(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))

    assert providers._local_model_is_cached("BAAI/bge-small-en-v1.5") is False


def test_non_test_code_has_no_placeholder_embedding_backend():
    package = Path(providers.__file__).parent
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (package / "providers.py", package / "rag.py")
    )
    assert "LocalHashEmbeddings" not in sources
    assert "hashlib" not in sources


def test_openrouter_chat_model_receives_api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    config = AppConfig(
        provider="openrouter",
        chat_model="openrouter/free",
        embedding_provider="auto",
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

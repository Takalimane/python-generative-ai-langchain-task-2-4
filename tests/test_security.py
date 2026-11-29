"""Offline security and correctness tests shared by console and UI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import sys
import warnings

import httpx
import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_agent_app.config import AppConfig
from rag_agent_app.diagnostics import (
    configure_console_utf8,
    describe_key,
    install_redacting_logs,
    is_openrouter_free_daily_limit,
    openrouter_daily_limit_hint,
    preflight_openrouter,
    provider_error_summary,
    redact_secrets,
    sanitize_key,
)
from rag_agent_app.providers import build_chat_model, build_embeddings
from rag_agent_app.rag import NOT_FOUND_MESSAGE, DocumentIndex, format_answer
from rag_agent_app.tools import calculate, read_local_file, run_tool
from rag_agent_app.ui.chat import redact_text, rendered_answer


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


def test_openrouter_uses_openai_api_key_field_and_headers():
    config = AppConfig(
        provider="openrouter",
        chat_model="openrouter/free",
        embedding_provider="gemini",
        tavily_key=None,
        openrouter_key="sk-or-test-key",
    )
    model = build_chat_model(config)
    assert model.openai_api_key.get_secret_value() == "sk-or-test-key"
    assert model.openai_api_base == "https://openrouter.ai/api/v1"
    assert "HTTP-Referer" in model.default_headers
    assert "X-Title" in model.default_headers


def test_gemini_chat_and_embeddings_receive_explicit_key():
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="AIza" + "1" * 30,
    )
    chat = build_chat_model(config)
    embeddings = build_embeddings(config)
    assert chat.google_api_key.get_secret_value() == config.gemini_key
    assert embeddings.google_api_key is not None


def test_describe_key_flags_never_include_secret():
    raw = "sk-or-" + "x" * 40
    flags = describe_key(raw)
    assert flags["present"] and flags["prefix_ok"]
    assert raw not in str(flags)


def test_redact_secrets_covers_key_shapes():
    text = "key sk-or-abcdefghijkl and AIza12345678901234567890 and Bearer secret"
    assert "sk-or-abcdefghijkl" not in redact_secrets(text)
    assert "AIza12345678901234567890" not in redact_secrets(text)
    assert "Bearer secret" not in redact_secrets(text)


def test_redact_secrets_covers_user_id_fields():
    assert "user-42" not in redact_secrets("user_id=user-42")
    assert "abc123" not in redact_secrets('user_id: "abc123"')


def test_redact_secrets_covers_ids_metadata_and_headers():
    text = (
        'GET failed: Authorization: Bearer abc123def456, '
        'request_id="req-8f3a1c2d4e5b", '
        'metadata={"limit":50,"remaining":0}'
    )
    cleaned = redact_secrets(text)
    assert "abc123def456" not in cleaned
    assert "req-8f3a1c2d4e5b" not in cleaned
    assert '{"limit":50,"remaining":0}' not in cleaned
    assert "Authorization: [REDACTED]" in cleaned
    assert "request_id=[REDACTED]" in cleaned


RAW_OPENROUTER_429 = (
    '429 Too Many Requests: {"error":{"code":429,'
    '"message":"free-models-per-day limit reached",'
    '"limit_source":"openrouter_free_tier_daily",'
    '"metadata":{"limit":50,"remaining":0},'
    '"user_id":"user-8f3a1c2d4e5b"}}'
)


class FakeRateLimitError(Exception):
    def __init__(self, message: str, headers: dict | None = None) -> None:
        super().__init__(message)
        self.status_code = 429
        self.headers = headers or {}


def test_provider_error_summary_never_prints_openrouter_body():
    exc = FakeRateLimitError(RAW_OPENROUTER_429)
    summary = provider_error_summary(exc, "chat", "openrouter", "openrouter/free")
    assert is_openrouter_free_daily_limit(exc)
    assert summary.startswith("chat error: openrouter/openrouter/free")
    assert "status 429" in summary
    assert "OpenRouter free daily limit reached (50 requests/day without credits)" in summary
    for leaked in (
        "user-8f3a1c2d4e5b",
        "free-models-per-day",
        "limit_source",
        "metadata",
        "Too Many Requests",
    ):
        assert leaked not in summary


def test_openrouter_daily_limit_uses_local_reset_header():
    epoch_ms = int(datetime.now().timestamp() * 1000) + 3_600_000
    exc = FakeRateLimitError(
        RAW_OPENROUTER_429,
        headers={"X-RateLimit-Reset": str(epoch_ms)},
    )
    hint = openrouter_daily_limit_hint(exc)
    assert "Resets at 20" in hint
    assert "Options: wait for reset, or use another provider." in hint


def test_preflight_openrouter_uses_free_get_key_endpoint_only(monkeypatch):
    calls: list[str] = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(status_code=200)

    def no_post(*args, **kwargs):
        raise AssertionError("completion request must not be used for Test connection")

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", no_post)
    assert preflight_openrouter("sk-or-" + "k" * 30) == (200, "Verified")
    assert calls == ["https://openrouter.ai/api/v1/key"]


def test_sanitize_key_strips_bearer_quotes_and_spaces():
    assert sanitize_key('  Bearer "sk-or-abc123"  ') == "sk-or-abc123"


def test_calculator_rejects_exponent_bomb_and_long_input():
    assert "too large" in calculate("9**9**9")
    assert "too long" in calculate("1+" * 200)


def test_calculator_allows_standard_math():
    assert calculate("(12 + 3) * 2") == "30"
    assert calculate("sqrt(16)") == "4.0"


def test_calculator_strips_trailing_equals_and_whitespace():
    assert calculate("  (12 + 3) * 2 = ") == "30"
    assert calculate("`17*23`") == "391"


def test_file_reader_denies_secrets_dotfiles_and_escapes(tmp_path, monkeypatch):
    root = Path.cwd() / "workspace"
    monkeypatch.setattr("rag_agent_app.tools.ALLOWED_ROOT", root.resolve())
    assert "restricted" in read_local_file("../checkpoint.md")
    assert "restricted" in read_local_file(".env")
    assert "restricted" in read_local_file(".env.local")
    assert "restricted" in read_local_file(".git/config")
    assert "restricted" in read_local_file("sub/.hidden")
    assert "restricted" in read_local_file("C:/Windows/win.ini")


def test_file_reader_redacts_keys_in_file_contents(tmp_path, monkeypatch):
    import rag_agent_app.tools as tools

    monkeypatch.setattr(tools, "ALLOWED_ROOT", tmp_path.resolve())
    target = tmp_path / "secrets.txt"
    target.write_text("key=sk-or-" + "s" * 30, encoding="utf-8")
    assert "[REDACTED]" in read_local_file("secrets.txt")


def test_file_reader_accepts_workspace_prefix_leading_slash_and_bare_name(tmp_path, monkeypatch):
    import rag_agent_app.tools as tools

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("hello workspace", encoding="utf-8")
    monkeypatch.setattr(tools, "ALLOWED_ROOT", root.resolve())

    for requested in (
        "notes.txt",
        "workspace/notes.txt",
        "./workspace/notes.txt",
        "/notes.txt",
        "/workspace/notes.txt",
    ):
        assert read_local_file(requested) == "hello workspace"


def test_file_reader_missing_file_lists_available_files(tmp_path, monkeypatch):
    import rag_agent_app.tools as tools

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("present", encoding="utf-8")
    (root / "README.txt").write_text("present", encoding="utf-8")
    monkeypatch.setattr(tools, "ALLOWED_ROOT", root.resolve())

    message = read_local_file("missing.txt")
    assert "file not found" in message
    assert "Available files:" in message
    assert "notes.txt" in message
    assert "README.txt" in message


def test_configure_console_utf8_reconfigures_streams(monkeypatch):
    class Stream:
        def __init__(self):
            self.calls: list[dict] = []

        def reconfigure(self, **kwargs):
            self.calls.append(kwargs)

    out, err = Stream(), Stream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    configure_console_utf8()
    assert out.calls == [{"encoding": "utf-8"}]
    assert err.calls == [{"encoding": "utf-8"}]


def test_install_redacting_logs_suppresses_tavily_deprecation():
    install_redacting_logs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn("TavilySearchResults is deprecated", DeprecationWarning)
    assert not any("TavilySearchResults" in str(item.message) for item in caught)


def test_run_tool_timeout_is_bounded():
    import time

    def slow(_):
        time.sleep(0.3)
        return "late"

    start = time.perf_counter()
    assert "timed out" in run_tool(slow, "", timeout=0.05)
    assert time.perf_counter() - start < 0.25


def test_rendered_answer_escapes_html_and_invalid_citations():
    output = rendered_answer('<img src=x onerror=alert(1)> [1] [9]', [{"source": "a.pdf"}])
    assert "&lt;img" in output
    assert "<img" not in output
    assert "onerror=alert" in output
    assert '[9]' in output
    assert '<span class="ks-citation">[1]</span>' in output


def test_ui_redaction_matches_diagnostics():
    secret = "sk-or-" + "q" * 30
    assert secret not in redact_text(secret)


def test_format_answer_uses_only_cited_locations_and_preserves_abstention():
    docs = [
        Document(page_content="x", metadata={"location": "sample.pdf, p.1"}),
        Document(page_content="y", metadata={"location": "sample.pdf, p.2"}),
    ]
    result = format_answer("The answer is 42 [1].", docs)
    assert result == "The answer is 42 [1].\nSources: sample.pdf, p.1"
    assert "p.2" not in result
    assert format_answer("No citation.", docs) == "No citation."
    assert format_answer(NOT_FOUND_MESSAGE, docs) == NOT_FOUND_MESSAGE


def test_document_index_adds_one_page_citations(tmp_path):
    document = tmp_path / "report.pdf"
    document.write_bytes(b"%PDF-1.4 not used")
    index = DocumentIndex(FakeEmbeddings())
    text = tmp_path / "notes.txt"
    text.write_text("Alpha beta gamma delta.", encoding="utf-8")
    index.load_files([text])
    chunks = index.retrieve("alpha", k=1)
    assert chunks[0].metadata["location"].startswith("notes.txt, chunk ")


def test_batch_embedding_retries_on_rate_limit():
    from rag_agent_app.rag import embed_with_backoff

    class Flaky(FakeEmbeddings):
        def __init__(self):
            self.calls = 0

        def embed_documents(self, texts):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 rate limit exceeded")
            return super().embed_documents(texts)

    sleeps = []
    vectors = embed_with_backoff(Flaky(), ["a", "b"], batch_size=1, sleep=sleeps.append)
    assert len(vectors) == 2
    assert sleeps == [1.0]

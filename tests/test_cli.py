"""CLI smoke tests using fakes only: no keys, no network."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_agent_app import agent_cli, rag_cli
from rag_agent_app.config import AppConfig
from rag_agent_app.providers import EmbeddingBundle, EmbeddingSpec


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


def _config(embedding_provider: str = "local") -> AppConfig:
    return AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider=embedding_provider,
        tavily_key=None,
        gemini_key="AIza" + "1" * 30,
    )


def _bundle(backend: str = "local") -> EmbeddingBundle:
    return EmbeddingBundle(
        FakeEmbeddings(),
        EmbeddingSpec(
            backend,
            f"models/{backend}-fake",
            2,
        ),
    )


def _patch_rag(monkeypatch, backend: str = "local", config: AppConfig | None = None):
    monkeypatch.setattr(rag_cli, "_config", lambda args: config or _config(backend))
    monkeypatch.setattr(rag_cli, "_embeddings", lambda args: _bundle(backend))
    monkeypatch.setattr(
        rag_cli,
        "build_chat_model",
        lambda cfg: FakeListChatModel(
            responses=[
                "Aurora studies coastal weather [1].",
                "Aurora studies coastal weather [1].",
            ]
        ),
    )


@pytest.mark.parametrize(
    ("environment", "expected_provider", "expected_model"),
    [
        ({}, "gemini", "gemini-2.0-flash"),
        ({"GEMINI_API_KEY": "test-gemini-key"}, "gemini", "gemini-2.0-flash"),
        ({"OPENROUTER_API_KEY": "test-openrouter-key"}, "openrouter", "openrouter/free"),
        ({"OPENAI_API_KEY": "test-openai-key"}, "openai", "gpt-4o-mini"),
        (
            {"GEMINI_API_KEY": "test-gemini-key", "OPENROUTER_API_KEY": "test-openrouter-key"},
            "gemini",
            "gemini-2.0-flash",
        ),
    ],
)
def test_both_clis_default_provider_and_model_from_keys(
    monkeypatch, environment, expected_provider, expected_model
):
    for name in (
        "AI_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "EMBEDDING_PROVIDER",
        "EMBEDDINGS_BACKEND",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    agent_config = agent_cli._config(SimpleNamespace(provider=None, model=None))
    rag_config = rag_cli._config(
        SimpleNamespace(provider=None, model=None, embeddings=None)
    )

    for config in (agent_config, rag_config):
        assert config.provider == expected_provider
        assert config.chat_model == expected_model


def test_agent_cli_help_exposes_required_flags(capsys):
    try:
        agent_cli.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    for flag in ("--ask", "--provider", "--model", "--max-steps", "--no-color", "--mode", "--save"):
        assert flag in output
    assert "default: 6" in output
    assert "key-aware" in output


def test_rag_cli_help_exposes_provider_and_embedding_flags(capsys):
    try:
        rag_cli.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    for flag in ("--provider", "--model", "--embeddings", "--max-distance", "--verbose", "--save"):
        assert flag in output


def test_rag_cli_accepts_common_flags_after_subcommand(monkeypatch, capsys, tmp_path):
    _patch_rag(monkeypatch)
    document = tmp_path / "notes.txt"
    document.write_text("Aurora studies coastal weather.", encoding="utf-8")
    target = tmp_path / "index"

    code = rag_cli.main(
        [
            "index",
            str(document),
            "--index-dir",
            str(target),
            "--provider",
            "openrouter",
            "--model",
            "openrouter/free",
            "--embeddings",
            "local",
        ]
    )

    assert code == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "chat: gemini/gemini-2.0-flash | embeddings: local"


def test_agent_cli_one_shot_with_scripted_model(monkeypatch, capsys):
    config = _config("gemini")
    model = type(
        "Model",
        (),
        {
            "invoke": lambda self, messages: type(
                "Response",
                (),
                {"content": "Final Answer: 30"},
            )()
        },
    )()
    monkeypatch.setattr(agent_cli, "_config", lambda args: config)
    monkeypatch.setattr(agent_cli, "_model", lambda cfg: model)
    assert agent_cli.main(["--ask", "what is 15*2", "--no-color"]) == 0
    output = capsys.readouterr().out
    assert "Final Answer: 30" in output
    assert "Traceback" not in output


def test_agent_cli_rejects_zero_max_steps(monkeypatch, capsys):
    assert agent_cli.main(["--ask", "q", "--max-steps", "0", "--no-color"]) == 1
    captured = capsys.readouterr()
    assert "max-steps" in (captured.out + captured.err)


def test_agent_cli_uses_friendly_error_for_model_failures(monkeypatch, capsys):
    config = _config("gemini")

    class BrokenModel:
        def invoke(self, messages, stop=None):
            raise RuntimeError("boom")

    monkeypatch.setattr(agent_cli, "_config", lambda args: config)
    monkeypatch.setattr(agent_cli, "_model", lambda cfg: BrokenModel())
    assert agent_cli.main(["--ask", "q", "--no-color"]) == 0
    captured = capsys.readouterr()
    assert "Request could not be completed" in captured.out
    assert "Traceback" not in (captured.out + captured.err)


def test_agent_cli_save_writes_redacted_utf8_markdown(monkeypatch, capsys, tmp_path):
    config = _config("gemini")
    secret = "sk-or-" + "a" * 30
    replies = [
        "Thought: compute\nAction: calculator\nAction Input: 2+2",
        "Final Answer: café user_id=user-42",
    ]

    class ScriptedModel:
        def invoke(self, messages, stop=None):
            return type("Response", (), {"content": replies.pop(0)})()

    monkeypatch.setattr(agent_cli, "_config", lambda args: config)
    monkeypatch.setattr(agent_cli, "_model", lambda cfg: ScriptedModel())
    monkeypatch.setattr(
        "rag_agent_app.agent.TOOL_FUNCTIONS",
        {"calculator": lambda value: f"key={secret} user_id=user-42"},
    )

    target = tmp_path / "runs" / "report.md"
    assert agent_cli.main([
        "--ask", "café question", "--save", str(target), "--no-color"
    ]) == 0
    content = target.read_text(encoding="utf-8")
    assert "# Agent run" in content
    assert "Timestamp:" in content
    assert "- Provider: gemini" in content
    assert "- Model: gemini-2.0-flash" in content
    assert "## Transcript" in content
    assert "café question" in content
    assert "café user_id=[REDACTED]" in content
    assert secret not in content
    assert "user-42" not in content
    assert "Traceback" not in capsys.readouterr().out


def test_rag_cli_index_and_ask_with_fakes(monkeypatch, capsys, tmp_path):
    _patch_rag(monkeypatch)
    directory = str(tmp_path / "index")
    document = tmp_path / "notes.txt"
    document.write_text("Aurora studies coastal weather and shorebirds.", encoding="utf-8")

    assert rag_cli.main(["--index-dir", directory, "index", str(document)]) == 0
    assert "Indexed" in capsys.readouterr().out
    metadata = json.loads((Path(directory) / "embedding.json").read_text(encoding="utf-8"))
    assert metadata["backend"] == "local"
    assert metadata["dimension"] == 2

    assert rag_cli.main(["--index-dir", directory, "ask", "What is Aurora?"]) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "chat: gemini/gemini-2.0-flash | embeddings: local"
    assert "Aurora studies coastal weather" in output
    assert "Sources: notes.txt, chunk 1" in output
    assert "Retrieved passages:" not in output


def test_rag_cli_verbose_shows_full_passages(monkeypatch, capsys, tmp_path):
    _patch_rag(monkeypatch)
    directory = str(tmp_path / "index")
    document = tmp_path / "notes.txt"
    document.write_text("Aurora studies coastal weather and shorebirds.", encoding="utf-8")
    assert rag_cli.main(["--index-dir", directory, "index", str(document)]) == 0
    capsys.readouterr()

    assert rag_cli.main(
        ["--index-dir", directory, "ask", "What is Aurora?", "--verbose"]
    ) == 0

    output = capsys.readouterr().out
    assert "Retrieved passages:" in output
    assert "[1] notes.txt, chunk 1:" in output


def test_rag_cli_save_accepts_options_before_and_after_subcommand(monkeypatch, capsys, tmp_path):
    _patch_rag(monkeypatch)
    monkeypatch.setattr(
        rag_cli,
        "build_chat_model",
        lambda cfg: FakeListChatModel(responses=["café user_id=user-42 [1]."]),
    )
    document = tmp_path / "notes.txt"
    document.write_text("Aurora studies coastal weather.", encoding="utf-8")
    directory = str(tmp_path / "index")
    before = tmp_path / "before.md"
    after = tmp_path / "after.md"

    assert rag_cli.main([
        "--save", str(before), "--index-dir", directory,
        "index", str(document), "--embeddings", "local",
    ]) == 0
    assert "# RAG run" in before.read_text(encoding="utf-8")

    capsys.readouterr()
    assert rag_cli.main([
        "ask", "Quel est Aurora?", "--index-dir", directory,
        "--save", str(after), "--embeddings", "local",
    ]) == 0
    content = after.read_text(encoding="utf-8")
    assert "Quel est Aurora?" in content
    assert "café user_id=[REDACTED]" in content
    assert "user-42" not in content


def test_rag_cli_never_prints_raw_openrouter_error_body(monkeypatch, capsys, tmp_path):
    raw = (
        '429 Too Many Requests: {"error":{"code":429,'
        '"message":"free-models-per-day limit reached",'
        '"limit_source":"openrouter_free_tier_daily",'
        '"metadata":{"limit":50,"remaining":0},'
        '"user_id":"user-8f3a1c2d4e5b"}}'
    )

    class BodyError(Exception):
        status_code = 429

        def __init__(self, text: str) -> None:
            super().__init__(text)

    monkeypatch.setenv("AI_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-" + "k" * 30)
    monkeypatch.setattr(rag_cli, "_embeddings", lambda args: (_ for _ in ()).throw(BodyError(raw)))

    assert rag_cli.main(["ask", "q", "--index-dir", str(tmp_path / "missing")]) == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "embedding error: openrouter/openrouter/free" in output
    assert "status 429" in output
    for leaked in (
        "user-8f3a1c2d4e5b",
        "free-models-per-day",
        "limit_source",
        "metadata",
        "Too Many Requests",
    ):
        assert leaked not in output


def test_rag_cli_missing_index_exits_cleanly(monkeypatch, capsys, tmp_path):
    _patch_rag(monkeypatch)
    code = rag_cli.main(["--index-dir", str(tmp_path / "missing"), "ask", "q"])
    assert code == 1
    assert "retrieval error" in capsys.readouterr().err.lower()


def test_rag_cli_refuses_backend_mismatch_with_rebuild_hint(monkeypatch, capsys, tmp_path):
    _patch_rag(monkeypatch)
    directory = tmp_path / "index"
    directory.mkdir()
    (directory / "embedding.json").write_text(
        json.dumps({"backend": "gemini", "model": "models/gemini", "dimension": 2}),
        encoding="utf-8",
    )

    code = rag_cli.main(["--index-dir", str(directory), "ask", "q"])

    captured = capsys.readouterr()
    assert code == 1
    assert "retrieval error" in captured.err.lower()
    assert "rebuild with: rag_cli index" in captured.err


def test_rag_cli_rebuild_replaces_stale_index(monkeypatch, capsys, tmp_path):
    _patch_rag(monkeypatch)
    directory = tmp_path / "index"
    directory.mkdir()
    (directory / "embedding.json").write_text(
        json.dumps({"backend": "openai", "model": "text-embedding-3-small", "dimension": 1536}),
        encoding="utf-8",
    )
    stale = directory / "stale.txt"
    stale.write_text("old index", encoding="utf-8")
    document = tmp_path / "notes.txt"
    document.write_text("Aurora studies coastal weather.", encoding="utf-8")

    code = rag_cli.main(["--index-dir", str(directory), "index", str(document)])

    assert code == 0
    assert not stale.exists()
    metadata = json.loads((directory / "embedding.json").read_text(encoding="utf-8"))
    assert metadata["backend"] == "local"

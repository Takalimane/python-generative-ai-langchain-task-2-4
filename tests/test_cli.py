"""CLI smoke tests using fakes only: no keys, no network."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_agent_app import agent_cli, rag_cli
from rag_agent_app.config import AppConfig


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


def test_agent_cli_help_exposes_required_flags(capsys):
    try:
        agent_cli.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    for flag in ("--ask", "--provider", "--model", "--max-steps", "--no-color", "--mode", "--save"):
        assert flag in output
    assert "default: 8" in output
    assert "key-aware" in output


def test_rag_cli_help_exposes_provider_flags(capsys):
    try:
        rag_cli.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    assert "--provider" in output
    assert "--model" in output


def test_agent_cli_one_shot_with_scripted_model(monkeypatch, capsys):
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="AIza" + "1" * 30,
    )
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
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="AIza" + "1" * 30,
    )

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
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="AIza" + "1" * 30,
    )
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
    config = AppConfig(
        provider="gemini",
        chat_model="gemini-2.0-flash",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="AIza" + "1" * 30,
    )
    monkeypatch.setattr(rag_cli, "_embeddings", lambda args: (FakeEmbeddings(), config))
    monkeypatch.setattr(
        rag_cli,
        "_chat_model",
        lambda cfg: FakeListChatModel(responses=["Aurora studies coastal weather [1]."]),
    )

    directory = str(tmp_path / "index")
    document = tmp_path / "notes.txt"
    document.write_text("Aurora studies coastal weather and shorebirds.", encoding="utf-8")

    assert rag_cli.main(["--index-dir", directory, "index", str(document)]) == 0
    assert "Indexed" in capsys.readouterr().out

    assert rag_cli.main(["--index-dir", directory, "ask", "What is Aurora?"]) == 0
    output = capsys.readouterr().out
    assert "Aurora studies coastal weather" in output
    assert "Sources: notes.txt, chunk 1" in output


def test_rag_cli_missing_index_exits_cleanly(monkeypatch, capsys, tmp_path):
    config = AppConfig(
        provider="gemini",
        chat_model="x",
        embedding_provider="gemini",
        tavily_key=None,
        gemini_key="k",
    )
    monkeypatch.setattr(rag_cli, "_embeddings", lambda args: (FakeEmbeddings(), config))
    code = rag_cli.main(["--index-dir", str(tmp_path / "missing"), "ask", "q"])
    assert code == 1
    assert "not found" in capsys.readouterr().err.lower()

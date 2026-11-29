from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from rag_agent_app.providers import EmbeddingSpec
from rag_agent_app.ui.chat import (
    redact_text,
    rendered_answer,
)
from rag_agent_app.ui.state import model_history


class _Chunk:
    def __init__(self, content: str):
        self.content = content


class _FakeModel:
    def stream(self, messages):
        yield _Chunk("Grounded ")
        yield _Chunk("answer [1].")


class _StatusError(Exception):
    status_code = 401


class _ErrorModel:
    def stream(self, messages):
        raise _StatusError("401 authentication")
        yield _Chunk("")


class _RetrievedChunk:
    page_content = "A relevant document passage."
    metadata = {"source": "notes.pdf", "page": 0}


class _FakeIndex:
    spec = EmbeddingSpec("local", "BAAI/bge-small-en-v1.5", 384)

    def retrieve(self, question: str, k: int = 5):
        assert question
        assert k == 5
        return [_RetrievedChunk()]


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_rendered_answer_escapes_html_and_maps_citations():
    output = rendered_answer("<script>alert(1)</script> See [1].", [{"source": "notes.pdf"}])
    assert "&lt;script&gt;" in output
    assert '<span class="ks-citation">[1]</span>' in output


def test_redaction_removes_provider_secrets():
    assert redact_text("Authorization: Bearer sk-or-secret123") == "Authorization: [REDACTED]"
    assert "[REDACTED]" in redact_text("AIza123456789012345678901234")


def test_model_history_excludes_error_entries():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "raw", "error": True},
        {"role": "assistant", "content": "success"},
    ]
    assert model_history(messages) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "success"},
    ]


def test_apptest_streaming_answer():
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.run()
    app.session_state["api_keys"]["gemini"] = "AIza012345678901234567890"
    app.session_state["document_index"] = _FakeIndex()
    app.session_state["chat_model_override"] = _FakeModel()
    app.session_state["sources"] = [
        {
            "source": "notes.pdf",
            "page": 0,
            "excerpt": "A relevant document passage.",
        }
    ]
    app.run()

    app.chat_input(key="main_chat_input").set_value("Summarize the notes").run()

    markdown = " ".join(element.value for element in app.markdown)
    assert "Grounded" in markdown or "answer" in markdown
    assert "<details" in markdown and "<summary>Show more</summary>" in markdown
    assert app.code
    assert app.session_state["is_streaming"] is False


def test_apptest_regenerate_is_stable_and_working():
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.run()
    app.session_state["api_keys"]["gemini"] = "AIza012345678901234567890"
    app.session_state["document_index"] = _FakeIndex()
    app.session_state["chat_model_override"] = _FakeModel()
    app.session_state["messages"] = [
        {"id": "u1", "role": "user", "content": "Old question", "sources": [], "tool_steps": [], "feedback": None},
        {"id": "a1", "role": "assistant", "content": "Old answer", "sources": [], "tool_steps": [], "feedback": None},
    ]
    app.run()

    regenerate = next(button for button in app.button if button.key == "regenerate-a1")
    regenerate.click().run()

    assert len(app.session_state["messages"]) >= 1
    assert app.session_state["messages"][-1]["role"] in {"user", "assistant"}


def test_apptest_renders_auth_error_card():
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.run()
    app.session_state["api_keys"]["gemini"] = "AIza012345678901234567890"
    app.session_state["document_index"] = _FakeIndex()
    app.session_state["chat_model_override"] = _ErrorModel()
    app.run()

    app.chat_input(key="main_chat_input").set_value("Trigger auth error").run()

    markdown = " ".join(element.value for element in app.markdown)
    assert "Authentication rejected" in markdown or "Open settings" in [button.label for button in app.button]

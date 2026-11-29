from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, MutableMapping

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from .providers import EmbeddingSpec
from .rag import DocumentIndex


DEMO_ENV = "KS_DEMO"
DEMO_STATES = (
    "onboarding",
    "chat-answer-citations",
    "tool-timeline",
    "error-card",
    "settings-dialog",
    "sources-panel",
    "mobile-chat",
    "mobile-sidebar-open",
)


class DemoChatModel:
    def stream(self, messages: Any):
        yield from ("Grounded ", "answer ", "[1].")

    def invoke(self, messages: Any) -> AIMessage:
        return AIMessage(content="Grounded answer [1].")

    def bind_tools(self, tools: Any, **kwargs: Any) -> "DemoChatModel":
        return self


class DemoEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text) % 7 + 1), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text) % 7 + 1), 1.0]


def demo_enabled() -> bool:
    return os.getenv(DEMO_ENV) == "1"


def demo_state_from_query(params: MutableMapping[str, Any]) -> str | None:
    value = params.get("demo_state")
    return str(value) if value else None


def _source(name: str, page: int, excerpt: str) -> dict[str, Any]:
    return {"source": name, "page": page, "excerpt": excerpt}


def _message(
    message_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    tool_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": message_id,
        "role": role,
        "content": content,
        "sources": sources or [],
        "tool_steps": tool_steps or [],
        "feedback": None,
        "timestamp": "2026-01-01T09:00:00",
    }


def _fake_index() -> DocumentIndex:
    with tempfile.TemporaryDirectory(prefix="ks-demo-") as directory:
        document = Path(directory) / "aurora-handbook.txt"
        document.write_text(
            "Aurora is a secure document workspace. "
            "It answers only from indexed passages and cites their page locations. "
            "The roadmap lists retrieval, citations, and redaction as core features.",
            encoding="utf-8",
        )
        index = DocumentIndex(
            DemoEmbeddings(),
            chunk_size=300,
            chunk_overlap=0,
            spec=EmbeddingSpec("local", "BAAI/bge-small-en-v1.5", 2),
        )
        index.load_files([document])
        return index


def _base_state(session_state: MutableMapping[str, Any]) -> None:
    session_state["messages"] = []
    session_state["sources"] = []
    session_state["documents"] = []
    session_state["indexed_files"] = []
    session_state["document_index"] = None
    session_state["chat_model_override"] = DemoChatModel()
    session_state["pending_prompt"] = None
    session_state["last_error"] = None
    session_state["active_sources_message_id"] = None
    session_state["api_keys"] = {
        "openrouter": "",
        "openai": "",
        "gemini": "",
        "tavily": "",
    }
    session_state["api_requests"] = 0
    session_state["offline_warning"] = "Offline demo · no provider requests"
    session_state["key_status"] = "not_set"
    session_state["key_verified_at"] = None
    session_state["key_reject_reason"] = None
    session_state["enable_web"] = False
    session_state["enable_calculator"] = True
    session_state["enable_file_reader"] = True
    session_state["doc_chunk_size"] = 1000
    session_state["doc_overlap"] = 150
    session_state["doc_top_k"] = 5
    session_state["sources_expanded"] = True
    session_state["onboarding"] = {"key": False, "upload": False, "ask": False}
    session_state["appearance"] = "system"
    session_state["open_settings_from_chat"] = False


def _with_conversation(session_state: MutableMapping[str, Any]) -> None:
    session_state["conversations"] = {
        "demo-conversation": {
            "id": "demo-conversation",
            "title": "Grounded answer demo",
            "created": "2026-01-01T09:00:00",
            "messages": list(session_state["messages"]),
        }
    }
    session_state["active_conversation_id"] = "demo-conversation"


def _answer_state(session_state: MutableMapping[str, Any], mobile: bool = False) -> None:
    sources = [
        _source("aurora-handbook.pdf", 2, "Aurora is a secure document workspace."),
        _source("aurora-handbook.pdf", 3, "The roadmap lists retrieval and citations as core features."),
    ]
    answer = (
        "Grounded answer: Aurora answers only from indexed passages and cites their page locations [1]. "
        "Its roadmap includes retrieval, citations, and redaction [2]."
    )
    session_state["document_index"] = _fake_index()
    session_state["documents"] = [{
        "name": "aurora-handbook.pdf",
        "type": "pdf",
        "pages": 4,
        "chunks": 18,
        "state": "Ready",
        "include": True,
    }]
    session_state["messages"] = [
        _message("demo-user", "user", "What does the handbook say about Aurora?"),
        _message("demo-answer", "assistant", answer, sources=sources),
    ]
    session_state["sources"] = sources
    session_state["active_sources_message_id"] = "demo-answer"
    _with_conversation(session_state)
    if mobile:
        session_state["sources_expanded"] = False


def seed_demo_state(state: str, session_state: MutableMapping[str, Any]) -> None:
    if state not in DEMO_STATES:
        raise ValueError(f"Unknown demo state: {state}")

    _base_state(session_state)

    if state == "onboarding":
        return

    if state in {"chat-answer-citations", "mobile-chat"}:
        _answer_state(session_state, mobile=state == "mobile-chat")
        return

    if state == "tool-timeline":
        sources = [_source("aurora-handbook.pdf", 2, "Aurora is a secure document workspace.")]
        steps = [
            {
                "name": "Knowledge search",
                "args": "query: What does the handbook say about Aurora?",
                "state": "done",
                "duration_ms": 42,
                "result": "Aurora is a secure document workspace.",
            },
            {
                "name": "Web search",
                "args": "query: secure document workspace",
                "state": "done",
                "duration_ms": 318,
                "result": "Retrieved two authoritative results.",
            },
            {
                "name": "Calculator",
                "args": "40 + 2",
                "state": "done",
                "duration_ms": 1,
                "result": "42",
            },
            {
                "name": "File reader",
                "args": "workspace/notes.txt",
                "state": "running",
                "duration_ms": 0,
                "result": "",
            },
        ]
        session_state["messages"] = [
            _message("demo-user", "user", "What does the handbook say about Aurora?"),
            _message(
                "demo-tools",
                "assistant",
                "Aurora is a secure document workspace [1].",
                sources=sources,
                tool_steps=steps,
            ),
        ]
        session_state["sources"] = sources
        session_state["active_sources_message_id"] = "demo-tools"
        _with_conversation(session_state)
        return

    if state == "error-card":
        session_state["messages"] = [
            _message("demo-user", "user", "Summarize the handbook")
        ]
        session_state["last_error"] = {
            "id": "demo-error",
            "title": "Authentication rejected",
            "hint": "Check the provider key and try again.",
            "code": "chat: 401",
            "auth": True,
            "question": "Summarize the handbook",
        }
        _with_conversation(session_state)
        return

    if state == "settings-dialog":
        session_state["api_keys"]["gemini"] = "demo-key"
        session_state["key_status"] = "verified"
        session_state["key_verified_at"] = "2026-01-01T09:00:00"
        session_state["open_settings_from_chat"] = True
        return

    if state == "sources-panel":
        _answer_state(session_state)
        session_state["sources"] = [
            _source("aurora-handbook.pdf", 1, "Aurora is a secure document workspace."),
            _source("aurora-handbook.pdf", 2, "Answers cite numbered page locations."),
            _source("aurora-handbook.pdf", 3, "The roadmap lists retrieval and citations."),
        ]
        session_state["messages"][-1]["sources"] = list(session_state["sources"])
        session_state["active_sources_message_id"] = "demo-answer"
        return

    if state == "mobile-sidebar-open":
        _answer_state(session_state, mobile=True)
        session_state["documents"] = [
            {
                "name": "aurora-handbook.pdf",
                "type": "pdf",
                "pages": 4,
                "chunks": 18,
                "state": "Ready",
                "include": True,
            },
            {
                "name": "roadmap.txt",
                "type": "txt",
                "pages": None,
                "chunks": 6,
                "state": "Ready",
                "include": True,
            },
        ]

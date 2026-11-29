from __future__ import annotations

from datetime import datetime, timedelta
from uuid import uuid4

import streamlit as st


def init_app_state() -> None:
    defaults = {
        "messages": [],
        "document_index": None,
        "embedding_backend": "auto",
        "sources": [],
        "indexed_files": [],
        "pending_prompt": None,
        "conversations": {},
        "active_conversation_id": None,
        "documents": [],
        "enable_web": False,
        "enable_calculator": True,
        "enable_file_reader": True,
        "key_status": "not_set",
        "is_streaming": False,
        "last_error": None,
        "active_sources_message_id": None,
        "stream_stop_requested": False,
        "regenerate_target": None,
        "retry_target": None,
        "key_verified_at": None,
        "key_reject_reason": None,
        "onboarding": {"key": False, "upload": False, "ask": False},
        "appearance": "system",
        "search_backend": "duckduckgo",
        "doc_chunk_size": 1000,
        "doc_overlap": 150,
        "doc_top_k": 5,
        "sources_expanded": True,
        "cited_source_indices": [],
        "indexing_progress": 0.0,
        "indexing_total": 0,
        "offline_warning": None,
        "api_requests": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def new_conversation(title: str = "New conversation") -> str:
    conversation_id = str(uuid4())
    st.session_state.conversations[conversation_id] = {
        "id": conversation_id,
        "title": title,
        "created": datetime.now().isoformat(),
        "messages": [],
    }
    st.session_state.active_conversation_id = conversation_id
    st.session_state.messages = []
    st.session_state.sources = []
    return conversation_id


def active_conversation() -> dict | None:
    conversation_id = st.session_state.active_conversation_id
    if not conversation_id:
        return None
    return st.session_state.conversations.get(conversation_id)


def auto_title(prompt: str) -> str:
    value = " ".join(prompt.strip().split())
    return value[:40] + ("..." if len(value) > 40 else "")


def add_message(role: str, content: str, sources=None, tool_steps=None) -> None:
    message = {
        "id": str(uuid4()),
        "role": role,
        "content": content,
        "sources": sources or [],
        "tool_steps": tool_steps or [],
        "feedback": None,
        "timestamp": datetime.now().isoformat(),
    }
    conversation = active_conversation()
    if conversation is None:
        conversation_id = new_conversation()
        conversation = st.session_state.conversations[conversation_id]
    st.session_state.messages.append(message)
    conversation["messages"].append(message)
    if role == "user" and conversation["title"] == "New conversation":
        conversation["title"] = auto_title(content)


def update_message(message_id: str, **changes) -> dict | None:
    for message in st.session_state.messages:
        if message["id"] == message_id:
            message.update(changes)
            conversation = active_conversation()
            if conversation:
                for stored in conversation["messages"]:
                    if stored["id"] == message_id:
                        stored.update(changes)
            return message
    return None


def remove_message(message_id: str) -> None:
    st.session_state.messages = [
        message for message in st.session_state.messages
        if message["id"] != message_id
    ]
    conversation = active_conversation()
    if conversation:
        conversation["messages"] = [
            message for message in conversation["messages"]
            if message["id"] != message_id
        ]


def model_history(messages: list[dict]) -> list[dict]:
    return [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message.get("role") in {"user", "assistant"}
        and isinstance(message.get("content"), str)
        and not message.get("error")
    ]


def conversation_groups() -> dict[str, list[dict]]:
    now = datetime.now()
    groups = {
        "Today": [],
        "Yesterday": [],
        "Previous 7 days": [],
        "Older": [],
    }
    for conversation in sorted(
        st.session_state.conversations.values(),
        key=lambda item: item["created"],
        reverse=True,
    ):
        created = datetime.fromisoformat(conversation["created"])
        age = now - created
        if age < timedelta(days=1):
            groups["Today"].append(conversation)
        elif age < timedelta(days=2):
            groups["Yesterday"].append(conversation)
        elif age < timedelta(days=7):
            groups["Previous 7 days"].append(conversation)
        else:
            groups["Older"].append(conversation)
    return groups

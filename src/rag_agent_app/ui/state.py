from __future__ import annotations

from datetime import datetime, timedelta
from uuid import uuid4

import streamlit as st


def init_app_state() -> None:
    defaults = {
        "messages": [],
        "document_index": None,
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
        "timestamp": datetime.now().isoformat(),
    }
    st.session_state.messages.append(message)

    conversation = active_conversation()
    if conversation is None:
        conversation_id = new_conversation()
        conversation = st.session_state.conversations[conversation_id]
    conversation["messages"].append(message)
    if role == "user" and conversation["title"] == "New conversation":
        conversation["title"] = auto_title(content)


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

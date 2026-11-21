from __future__ import annotations

import html
import os
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

from ..config import AppConfig
from ..diagnostics import preflight_openrouter, sanitize_key
from ..providers import build_embeddings
from ..rag import DocumentIndex
from .state import conversation_groups, new_conversation


def _provider_key(provider: str) -> str:
    return st.session_state.api_keys.get(provider, "")


def _key_status_label() -> str:
    status = st.session_state.key_status
    provider = st.session_state.provider
    if status == "verified":
        return f"{provider.title()} · Verified"
    if _provider_key(provider):
        return f"{provider.title()} · Set, untested"
    return f"{provider.title()} · No key"


@st.dialog("Settings")
def settings_dialog() -> None:
    provider = st.selectbox(
        "Model provider",
        options=["gemini", "openrouter", "openai"],
        index=["gemini", "openrouter", "openai"].index(st.session_state.provider),
        key="settings_provider",
    )

    key = st.text_input(
        "API key",
        type="password",
        value="",
        placeholder="Write-only API key",
        key="settings_api_key",
    )
    tavily_key = st.text_input(
        "Tavily key (optional)",
        type="password",
        value="",
        placeholder="Optional",
        key="settings_tavily_key",
    )

    col_apply, col_test = st.columns(2)
    with col_apply:
        if st.button("Apply", use_container_width=True, key="settings_apply"):
            try:
                sanitized = sanitize_key(key) if key else ""
                if key and not sanitized:
                    raise ValueError("Invalid API key")
                st.session_state.provider = provider
                if sanitized:
                    st.session_state.api_keys[provider] = sanitized
                    st.session_state.key_status = "set"
                if tavily_key:
                    st.session_state.api_keys["tavily"] = sanitize_key(tavily_key)
                st.toast("Settings applied")
            except Exception as exc:
                st.error(str(exc))

    with col_test:
        if st.button("Test connection", use_container_width=True, key="settings_test"):
            active_key = st.session_state.api_keys.get(provider, "")
            if provider == "openrouter":
                code, message = preflight_openrouter(active_key)
                if code == 200:
                    st.session_state.key_status = "verified"
                    st.success(message)
                else:
                    st.session_state.key_status = "rejected"
                    st.error(message)
            elif provider == "gemini":
                st.info("Gemini preflight requires a live API request.")
            else:
                st.info("OpenAI preflight requires a live API request.")


@st.dialog("Clear Knowledge Base")
def clear_documents_dialog() -> None:
    st.write("Remove all indexed documents and the current document index?")
    if st.button("Clear all", type="primary", use_container_width=True, key="clear_documents_confirm"):
        st.session_state.documents = []
        st.session_state.indexed_files = []
        st.session_state.document_index = None
        st.session_state.sources = []
        st.rerun()


@st.dialog("Rename conversation")
def rename_conversation_dialog(conversation_id: str) -> None:
    conversation = st.session_state.conversations[conversation_id]
    title = st.text_input("Conversation title", value=conversation["title"], key=f"rename_title_{conversation_id}")
    if st.button("Save", type="primary", use_container_width=True, key=f"rename_save_{conversation_id}"):
        conversation["title"] = title.strip() or "Untitled conversation"
        st.rerun()


@st.dialog("Delete conversation")
def delete_conversation_dialog(conversation_id: str) -> None:
    conversation = st.session_state.conversations[conversation_id]
    st.write(f'Delete "{html.escape(conversation["title"])}"?')
    if st.button("Delete", type="primary", use_container_width=True, key=f"delete_confirm_{conversation_id}"):
        st.session_state.conversations.pop(conversation_id, None)
        if st.session_state.active_conversation_id == conversation_id:
            if st.session_state.conversations:
                next_id = next(iter(st.session_state.conversations))
                switch_conversation(next_id)
            else:
                st.session_state.active_conversation_id = None
                st.session_state.messages = []
                st.session_state.sources = []
        st.rerun()


def switch_conversation(conversation_id: str) -> None:
    st.session_state.active_conversation_id = conversation_id
    conversation = st.session_state.conversations[conversation_id]
    st.session_state.messages = list(conversation["messages"])
    st.session_state.sources = []
    st.rerun()


def _export_markdown(conversation: dict) -> str:
    lines = [f"# {conversation['title']}", ""]
    for message in conversation["messages"]:
        role = "User" if message["role"] == "user" else "Assistant"
        lines.extend([f"## {role}", message["content"], ""])
    return "\n".join(lines)


def render_sidebar() -> bool:
    with st.sidebar:
        st.markdown("### Knowledge Studio")

        if st.button("＋  New chat", use_container_width=True, type="primary", key="sidebar_new_chat"):
            new_conversation()
            st.session_state.sources = []
            st.rerun()

        chat_search = st.text_input(
            "Search conversations",
            placeholder="Search chats",
            key="chat_search",
            label_visibility="collapsed",
        )

        st.markdown("#### Knowledge base")
        uploaded = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md", "csv"],
            accept_multiple_files=True,
            max_upload_size=20,
            key="sidebar_uploader",
            help="PDF, TXT, MD, or CSV · 20 MB per file",
        )

        if uploaded:
            known_names = {document["name"] for document in st.session_state.documents}
            for file in uploaded:
                if file.name not in known_names:
                    st.session_state.documents.append({
                        "name": file.name,
                        "type": Path(file.name).suffix.lower().lstrip(".") or "text",
                        "pages": None,
                        "chunks": None,
                        "state": "Queued",
                        "include": True,
                    })

        if st.session_state.documents:
            for document in st.session_state.documents:
                columns = st.columns([4.8, 1.1, 0.7])
                name = html.escape(document["name"])
                detail = "Queued"
                if document["pages"] is not None:
                    detail = f'{document["pages"]} pages · {document["chunks"] or 0} chunks'
                with columns[0]:
                    st.markdown(
                        f"**▣ {name}**  \n{detail} · {html.escape(document['state'])}",
                        help=document["name"],
                    )
                with columns[1]:
                    document["include"] = st.toggle(
                        "Include",
                        value=document["include"],
                        key=f"include_{document['name']}",
                        label_visibility="collapsed",
                    )
                with columns[2]:
                    if st.button("✕", key=f"remove_{document['name']}", help=f'Remove {document["name"]}'):
                        st.session_state.documents = [
                            item for item in st.session_state.documents
                            if item["name"] != document["name"]
                        ]
                        st.rerun()

        indexable = len([document for document in st.session_state.documents if document["include"]])
        if st.button(
            f"Index {indexable} file{'s' if indexable != 1 else ''}",
            use_container_width=True,
            type="primary",
            key="sidebar_index",
            disabled=indexable == 0,
        ):
            try:
                provider = st.session_state.provider
                base = AppConfig.from_env()
                config = AppConfig(
                    provider=provider,
                    chat_model=base.chat_model,
                    embedding_provider="openai" if provider == "openai" else "gemini",
                    tavily_key=st.session_state.api_keys["tavily"] or None,
                    openrouter_key=st.session_state.api_keys["openrouter"],
                    openai_key=st.session_state.api_keys["openai"],
                    gemini_key=st.session_state.api_keys["gemini"],
                )
                required_key = config.openai_key if config.embedding_provider == "openai" else config.gemini_key
                if not required_key:
                    raise ValueError("Add an API key in Settings before indexing")

                index = DocumentIndex(build_embeddings(config))
                selected = [document for document in st.session_state.documents if document["include"]]
                saved_paths = []
                progress = st.progress(0, text="Preparing files")
                with tempfile.TemporaryDirectory() as temp_dir:
                    for number, document in enumerate(selected, start=1):
                        matching = next(
                            (file for file in uploaded or [] if file.name == document["name"]),
                            None,
                        )
                        if matching is None:
                            continue
                        path = os.path.join(temp_dir, document["name"])
                        with open(path, "wb") as handle:
                            handle.write(matching.getbuffer())
                        document["state"] = "Indexing"
                        saved_paths.append(path)
                        progress.progress(number / max(len(selected), 1), text=f"Indexing {document['name']}")

                    count = index.load_files(saved_paths)
                for document in selected:
                    document["state"] = "Ready"
                    document["chunks"] = count // max(len(selected), 1)
                st.session_state.document_index = index
                st.session_state.indexed_files = [document["name"] for document in selected]
                progress.progress(1.0, text="Index complete")
                st.toast(f"{count} chunks indexed")
            except Exception as exc:
                for document in st.session_state.documents:
                    if document["state"] == "Indexing":
                        document["state"] = "Failed"
                st.error(str(exc))

        if st.session_state.documents:
            clear_col, _ = st.columns([1, 1])
            with clear_col:
                if st.button("Clear all", use_container_width=True, key="sidebar_clear_all"):
                    clear_documents_dialog()

        st.markdown("#### Tools")
        st.session_state.enable_web = st.toggle(
            "Web search",
            value=st.session_state.enable_web,
            key="tool_web_search",
        )
        st.session_state.enable_calculator = st.toggle(
            "Calculator",
            value=st.session_state.enable_calculator,
            key="tool_calculator",
        )
        st.session_state.enable_file_reader = st.toggle(
            "File reader",
            value=st.session_state.enable_file_reader,
            key="tool_file_reader",
        )
        backend = "Tavily" if st.session_state.api_keys["tavily"] else "DuckDuckGo"
        st.caption(f"Search backend: {backend}")

        st.markdown("#### Chats")
        query = chat_search.strip().lower()
        for group_name, conversations in conversation_groups().items():
            visible = [
                conversation
                for conversation in conversations
                if not query or query in conversation["title"].lower()
            ]
            if not visible:
                continue
            st.caption(group_name)
            for conversation in visible:
                conversation_id = conversation["id"]
                active = conversation_id == st.session_state.active_conversation_id
                row = st.columns([5.2, 0.7, 0.7])
                with row[0]:
                    if st.button(
                        conversation["title"],
                        use_container_width=True,
                        type="primary" if active else "tertiary",
                        key=f"chat_{conversation_id}",
                    ):
                        switch_conversation(conversation_id)
                with row[1]:
                    if st.button("Rename", key=f"rename_{conversation_id}", help="Rename conversation"):
                        rename_conversation_dialog(conversation_id)
                with row[2]:
                    if st.button("Delete", key=f"delete_{conversation_id}", help="Delete conversation"):
                        delete_conversation_dialog(conversation_id)

                markdown = _export_markdown(conversation)
                st.download_button(
                    "Export",
                    data=markdown,
                    file_name=f'{conversation["title"][:30].replace(" ", "-")}.md',
                    mime="text/markdown",
                    key=f"export_{conversation_id}",
                    use_container_width=True,
                )

        st.markdown("---")
        if st.button("⚙  Settings", use_container_width=True, key="sidebar_settings"):
            settings_dialog()
        st.caption(_key_status_label())
        st.caption("Knowledge Studio · v0.1")

    return st.session_state.enable_web

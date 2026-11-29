from __future__ import annotations

import html
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from ..config import AppConfig
from ..diagnostics import (
    StageError,
    describe_env,
    preflight_openrouter,
    provider_error_summary,
    redact_secrets,
    sanitize_key,
)
from ..providers import resolve_embeddings
from ..rag import DocumentIndex
from .state import conversation_groups, new_conversation


def _provider_key(provider: str) -> str:
    return st.session_state.api_keys.get(provider, "")


def count_api_request() -> None:
    st.session_state.api_requests = st.session_state.get("api_requests", 0) + 1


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
    provider = st.session_state.provider
    status = st.session_state.key_status
    active_key = st.session_state.api_keys.get(provider, "")

    if status == "verified" and st.session_state.key_verified_at:
        verified_at = datetime.fromisoformat(st.session_state.key_verified_at)
        chip_text = f"{provider.title()} · Verified {verified_at.strftime('%H:%M')}"
        chip_class = "ks-status-verified"
    elif status == "rejected":
        chip_text = f"{provider.title()} · Rejected ({html.escape(st.session_state.key_reject_reason or 'invalid key')})"
        chip_class = "ks-status-rejected"
    elif active_key:
        chip_text = f"{provider.title()} · Set, untested"
        chip_class = "ks-status-set"
    else:
        chip_text = f"{provider.title()} · Not set"
        chip_class = "ks-status-notset"

    st.markdown(
        f'<div class="ks-status-chip {chip_class}">'
        f'<span class="ks-status-dot-mini"></span>{chip_text}</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown('<div class="ks-settings-section"><strong>Provider</strong>', unsafe_allow_html=True)
    provider = st.selectbox(
        "Model provider",
        options=["gemini", "openrouter", "openai"],
        index=["gemini", "openrouter", "openai"].index(st.session_state.provider),
        key="settings_provider",
    )

    model_options = {
        "gemini": ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        "openrouter": ["openrouter/free", "openrouter/auto", "anthropic/claude-3-haiku"],
        "openai": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
    }
    current_models = model_options.get(provider, ["openrouter/free"])
    default_model = st.session_state.get("settings_model") or current_models[0]
    model_value = st.text_input(
        "Model",
        value=default_model,
        key="settings_model",
    )

    st.markdown('<div class="ks-settings-section"><strong>Embeddings</strong>', unsafe_allow_html=True)
    embedding_backend = st.selectbox(
        "Embedding backend",
        options=["auto", "local", "gemini", "openai"],
        index=["auto", "local", "gemini", "openai"].index(
            st.session_state.get("embedding_backend", "auto")
        ),
        format_func=lambda value: {
            "auto": "Auto (local unless a keyed backend works)",
            "local": "Local (fastembed, no API key)",
            "gemini": "Gemini",
            "openai": "OpenAI",
        }[value],
        key="settings_embedding_backend",
    )

    key = st.text_input(
        "API key",
        type="password",
        value="",
        placeholder="Write-only API key",
        key="settings_api_key",
    )

    testing = st.session_state.get("settings_testing", False)
    col_apply, col_test = st.columns(2)
    with col_apply:
        if st.button("Apply", use_container_width=True, key="settings_apply", disabled=testing):
            try:
                sanitized = sanitize_key(key) if key else ""
                if key and not sanitized:
                    raise ValueError("Invalid API key")
                st.session_state.provider = provider
                st.session_state.settings_model = model_value
                st.session_state.embedding_backend = embedding_backend
                if sanitized:
                    st.session_state.api_keys[provider] = sanitized
                    st.session_state.key_status = "set"
                    st.session_state.key_verified_at = None
                    st.session_state.key_reject_reason = None
                st.toast("Settings applied")
            except Exception as exc:
                st.error(redact_secrets(str(exc)))

    with col_test:
        if st.button(
            "Test connection",
            use_container_width=True,
            key="settings_test",
            disabled=testing or not active_key,
        ):
            st.session_state.settings_testing = True
            st.rerun()

    if testing:
        test_key = st.session_state.api_keys.get(provider, "")
        if not test_key:
            st.session_state.key_status = "rejected"
            st.session_state.key_reject_reason = "No key configured"
            st.session_state.settings_testing = False
            st.rerun()

        started = time.perf_counter()
        try:
            if provider == "openrouter":
                count_api_request()
                code, message = preflight_openrouter(test_key)
                message = redact_secrets(message)
                latency_ms = (time.perf_counter() - started) * 1000
                if code == 200:
                    st.session_state.key_status = "verified"
                    st.session_state.key_verified_at = datetime.now().isoformat()
                    st.session_state.key_reject_reason = None
                    st.success(f"Verified · {code} · {latency_ms:.0f} ms")
                else:
                    st.session_state.key_status = "rejected"
                    st.session_state.key_reject_reason = message
                    st.error(f"Rejected · {code} · {latency_ms:.0f} ms · {message}")
            else:
                latency_ms = (time.perf_counter() - started) * 1000
                st.session_state.key_status = "set"
                st.session_state.key_verified_at = None
                st.session_state.key_reject_reason = None
                st.info(f"Preflight not available for {provider.title()} · {latency_ms:.0f} ms")
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            detail = redact_secrets(str(exc))
            st.session_state.key_status = "rejected"
            st.session_state.key_reject_reason = detail
            st.error(f"Rejected · {latency_ms:.0f} ms · {html.escape(detail)}")
        finally:
            st.session_state.settings_testing = False
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="ks-settings-section"><strong>Search</strong>', unsafe_allow_html=True)
    backend_label = st.selectbox(
        "Search backend",
        options=["DuckDuckGo", "Tavily"],
        index=0 if st.session_state.search_backend == "duckduckgo" else 1,
        key="settings_search_backend",
    )
    st.session_state.search_backend = "duckduckgo" if backend_label == "DuckDuckGo" else "tavily"

    if st.session_state.search_backend == "tavily":
        tavily_key = st.text_input(
            "Tavily API key",
            type="password",
            value="",
            placeholder="Write-only Tavily key",
            key="settings_tavily_key",
        )
        if tavily_key:
            try:
                st.session_state.api_keys["tavily"] = sanitize_key(tavily_key)
            except Exception as exc:
                st.error(redact_secrets(str(exc)))
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="ks-settings-section"><strong>Documents</strong>', unsafe_allow_html=True)
    st.session_state.doc_chunk_size = st.number_input(
        "Chunk size", min_value=100, max_value=4000,
        value=int(st.session_state.doc_chunk_size), step=100, key="settings_chunk_size",
    )
    st.session_state.doc_overlap = st.number_input(
        "Overlap", min_value=0, max_value=1000,
        value=int(st.session_state.doc_overlap), step=50, key="settings_overlap",
    )
    st.session_state.doc_top_k = st.number_input(
        "Top-k", min_value=1, max_value=20,
        value=int(st.session_state.doc_top_k), step=1, key="settings_top_k",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="ks-settings-section"><strong>Appearance</strong>', unsafe_allow_html=True)
    st.session_state.appearance = st.selectbox(
        "Theme",
        options=["system", "light", "dark"],
        index=["system", "light", "dark"].index(st.session_state.appearance),
        key="settings_appearance",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="ks-settings-section"><strong>Diagnostics</strong>', unsafe_allow_html=True)
    env_flags = describe_env()
    diag_items = []
    for name, value in sorted(env_flags.items()):
        display = "set" if value is True else (str(value) if value else "not set")
        diag_items.append(f"{html.escape(name)}: {html.escape(display)}")
    st.caption(" · ".join(diag_items))
    st.caption(f"Requests this session: {st.session_state.get('api_requests', 0)}")
    st.markdown('</div>', unsafe_allow_html=True)

    free_help = {
        "gemini": "Gemini free tier: no billing required. Get a key at Google AI Studio.",
        "openrouter": (
            "OpenRouter free models: openrouter/free. Free tier allows 50 requests/day "
            "without credits; wait for reset or use another provider."
        ),
        "openai": "OpenAI requires a paid account or credits.",
    }
    st.markdown(
        f'<div class="ks-free-help"><strong>Free options</strong> '
        f'{html.escape(free_help.get(provider, ""))}</div>',
        unsafe_allow_html=True,
    )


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
        active_index = st.session_state.get("document_index")
        active_spec = getattr(active_index, "spec", None)
        selected_backend = st.session_state.get("embedding_backend", "auto")
        if active_spec is not None and selected_backend not in {"auto", active_spec.backend}:
            st.caption(
                f"Embeddings: indexed {active_spec.backend} · selected {selected_backend} "
                "(re-index required)"
            )
        elif active_spec is not None:
            st.caption(f"Embeddings: {active_spec.backend} · {active_spec.model}")
        else:
            st.caption(f"Embeddings: {selected_backend}")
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
                    embedding_provider=st.session_state.get("embedding_backend", "auto"),
                    tavily_key=st.session_state.api_keys["tavily"] or None,
                    openrouter_key=st.session_state.api_keys["openrouter"],
                    openai_key=st.session_state.api_keys["openai"],
                    gemini_key=st.session_state.api_keys["gemini"],
                )
                bundle = resolve_embeddings(config, notice=st.warning)
                index = DocumentIndex(
                    bundle.embeddings,
                    chunk_size=int(st.session_state.get("doc_chunk_size", 1000)),
                    chunk_overlap=int(st.session_state.get("doc_overlap", 150)),
                    spec=bundle.spec,
                )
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
                st.toast(
                    f"{count} chunks indexed with {bundle.spec.backend} embeddings"
                )
            except Exception as exc:
                for document in st.session_state.documents:
                    if document["state"] == "Indexing":
                        document["state"] = "Failed"
                if isinstance(exc, StageError):
                    st.error(
                        provider_error_summary(
                            exc, exc.stage, provider, st.session_state.settings_model
                        )
                    )
                else:
                    st.error(
                        provider_error_summary(
                            exc, "index", provider, st.session_state.settings_model
                        )
                    )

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

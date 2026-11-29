from __future__ import annotations

import os
import html
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool

from src.rag_agent_app.agent import build_agent
from src.rag_agent_app.config import AppConfig
from src.rag_agent_app.demo import demo_enabled, demo_state_from_query, seed_demo_state
from src.rag_agent_app.providers import build_chat_model
from src.rag_agent_app.rag import REBUILD_HINT, DocumentIndex
from src.rag_agent_app.tools import web_search
from src.rag_agent_app import safe_external_text
from src.rag_agent_app.diagnostics import (
    ProviderDailyLimitError,
    StageError,
    install_redacting_logs,
    provider_error_summary,
    redact_secrets,
    sanitize_key,
)
from src.rag_agent_app.ui.styles import knowledge_studio_css
from src.rag_agent_app.ui.sidebar import count_api_request, render_sidebar, settings_dialog
from src.rag_agent_app.ui.chat import (
    elapsed_ms,
    composer_placeholder,
    error_details,
    not_found_card,
    redact_text,
    render_answer,
    render_error_card,
    render_message_actions,
    render_offline_warning,
    render_onboarding,
    render_suggestion_chips,
    render_tool_timeline,
)
from src.rag_agent_app.ui.state import (
    add_message,
    init_app_state,
    model_history,
    remove_message,
)


_demo_enabled = demo_enabled()
_requested_demo_state = demo_state_from_query(st.query_params)
if _requested_demo_state and not _demo_enabled:
    st.error("Demo state refused: set KS_DEMO=1 explicitly.")
    st.stop()

if not _demo_enabled:
    load_dotenv()
install_redacting_logs()
st.set_page_config(
    page_title="Knowledge Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)
init_app_state()
if _requested_demo_state:
    seed_demo_state(_requested_demo_state, st.session_state)
st.markdown(knowledge_studio_css(), unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "document_index" not in st.session_state:
    st.session_state.document_index = None
if "sources" not in st.session_state:
    st.session_state.sources = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "provider" not in st.session_state:
    st.session_state.provider = os.getenv("AI_PROVIDER", "gemini").lower()
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "api_keys" not in st.session_state:
    st.session_state.api_keys = {
        "openrouter": sanitize_key(os.getenv("OPENROUTER_API_KEY")),
        "openai": sanitize_key(os.getenv("OPENAI_API_KEY")),
        "gemini": sanitize_key(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
        "tavily": sanitize_key(os.getenv("TAVILY_API_KEY")),
    }


def resolved_config() -> AppConfig:
    provider = st.session_state.provider
    base = AppConfig.from_env()
    embedding_provider = st.session_state.get("embedding_backend", "auto")
    return replace(
        base,
        provider=provider,
        chat_model=st.session_state.get("settings_model") or base.chat_model,
        embedding_provider=embedding_provider,
        openrouter_key=st.session_state.api_keys["openrouter"],
        openai_key=st.session_state.api_keys["openai"],
        gemini_key=st.session_state.api_keys["gemini"],
        tavily_key=st.session_state.api_keys["tavily"] or None,
    )


st.markdown(
    """
    <style>
    :root {
      --ink: #18212f;
      --muted: #6d7788;
      --line: #e8ebf0;
      --surface: #ffffff;
      --surface-2: #f7f8fa;
      --brand: #5b5ce2;
      --brand-soft: #f0f0ff;
      --green: #1f9d78;
    }
    html, body, [class*="css"] {
      font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
    }
    [data-testid="stAppViewContainer"] { background: #fbfbfc; }
    [data-testid="stMainBlockContainer"] {
      max-width: 1180px;
      padding: 0 1.5rem 1.5rem 1.5rem;
    }
    [data-testid="stSidebar"] {
      background: #f3f4f6;
      border-right: 1px solid #e5e7eb;
      min-width: 248px;
    }
    [data-testid="stSidebar"] > div:first-child {
      padding-top: 1.1rem;
      padding-left: 1.15rem;
      padding-right: 1.15rem;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
    [data-testid="stChatInput"] {
      border: 1px solid #dfe3ea;
      border-radius: 18px;
      box-shadow: 0 8px 28px rgba(23, 31, 44, 0.08);
      background: white;
      max-width: 820px;
      margin: 0 auto;
    }
    [data-testid="stChatInput"] textarea {
      min-height: 52px;
      font-size: 0.95rem;
    }
    [data-testid="stChatMessage"] {
      border: 0;
      background: transparent;
      padding: 0.5rem 0;
    }
    [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
      background: var(--brand);
    }
    [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"] {
      background: #202938;
    }
    .topbar {
      height: 64px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--line);
      background: rgba(251, 251, 252, 0.96);
      margin: 0 -1.5rem 0 -1.5rem;
      padding: 0 1.5rem;
      position: sticky;
      top: 0;
      z-index: 20;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .brand-mark {
      width: 34px; height: 34px; border-radius: 10px;
      background: linear-gradient(135deg, #6c70ef, #4547b8);
      color: white; display: grid; place-items: center;
      font-size: 17px; box-shadow: 0 6px 16px rgba(91,92,226,.22);
    }
    .brand-name { font-weight: 740; font-size: 1rem; letter-spacing: -0.02em; }
    .brand-status { color: var(--muted); font-size: 0.78rem; margin-top: 1px; }
    .status-dot {
      display: inline-block; width: 7px; height: 7px;
      border-radius: 50%; background: var(--green); margin-right: 5px;
    }
    .workspace-title {
      color: #424b5a;
      font-size: 0.72rem;
      font-weight: 750;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin: 0.2rem 0 0.6rem;
    }
    .side-section {
      border-top: 1px solid #e4e6ea;
      margin-top: 0.55rem;
      padding-top: 0.75rem;
    }
    .side-label {
      color: #7c8492;
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      margin-bottom: 0.35rem;
    }
    .new-chat {
      border: 1px solid #dde1e7;
      background: white;
      border-radius: 9px;
    }
    .welcome {
      max-width: 720px;
      margin: 13vh auto 0;
      text-align: center;
    }
    .welcome-kicker {
      color: var(--brand);
      font-size: 0.76rem;
      font-weight: 800;
      letter-spacing: 0.1em;
      text-transform: uppercase;
    }
    .welcome h1 {
      font-size: clamp(1.8rem, 4vw, 2.65rem);
      line-height: 1.08;
      letter-spacing: -0.045em;
      margin: 0.65rem 0 0.75rem;
    }
    .welcome p {
      color: var(--muted);
      max-width: 560px;
      margin: 0 auto 1.5rem;
      line-height: 1.65;
    }
    .prompt-grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 10px; }
    .source-panel {
      height: calc(100vh - 84px);
      border-left: 1px solid var(--line);
      padding: 1.15rem 0 1.15rem 1.15rem;
      position: sticky;
      top: 64px;
      overflow-y: auto;
    }
    .source-heading {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 0.8rem;
    }
    .source-heading strong { font-size: 0.88rem; }
    .source-count {
      color: #777f8d; background: #f0f1f3;
      border-radius: 999px; font-size: 0.72rem; padding: 3px 8px;
    }
    .source-card {
      border: 1px solid #e7e9ee;
      background: white;
      border-radius: 12px;
      padding: 11px 12px;
      margin-bottom: 8px;
      box-shadow: 0 3px 12px rgba(23,31,44,.025);
    }
    .source-card:hover { border-color: #cfd3de; }
    .source-index {
      width: 22px; height: 22px; border-radius: 7px;
      background: var(--brand-soft); color: var(--brand);
      display: inline-grid; place-items: center;
      font-size: 0.72rem; font-weight: 800; margin-right: 7px;
    }
    .source-name {
      font-size: 0.78rem; font-weight: 720;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      max-width: 190px; display: inline-block; vertical-align: middle;
    }
    .source-page { color: #888f9c; font-size: 0.72rem; margin-top: 2px; }
    .source-excerpt {
      color: #667085; font-size: 0.76rem; line-height: 1.5;
      margin-top: 8px; display: -webkit-box;
      -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden;
    }
    .empty-sources {
      border: 1px dashed #dde1e7; border-radius: 12px;
      padding: 24px 14px; text-align: center;
      color: #8a919d; font-size: 0.78rem;
    }
    .document-row {
      border: 1px solid #e4e6ea; background: white;
      border-radius: 10px; padding: 8px 9px;
      font-size: 0.76rem; margin-bottom: 6px;
    }
    .document-row strong { display: block; max-width: 180px; overflow: hidden; text-overflow: ellipsis; }
    .document-row span { color: #9299a5; font-size: 0.68rem; }
    .composer-status { color: #7a8290; font-size: 0.72rem; text-align: center; margin-top: 6px; }
    @media (max-width: 900px) {
      [data-testid="stSidebar"] { min-width: 210px; }
      .source-panel { display: none; }
      .topbar { padding: 0 0.8rem; margin-left: -0.8rem; margin-right: -0.8rem; }
      .welcome { margin-top: 8vh; }
      .prompt-grid { grid-template-columns: 1fr; }
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --ink: #edf0f6;
        --muted: #a8afbd;
        --line: #30343d;
        --surface: #1d2028;
        --surface-2: #171922;
        --brand: #8c8cff;
        --brand-soft: #29294a;
      }
      html, body, [class*="css"] { color: var(--ink); }
      [data-testid="stAppViewContainer"] { background: #111318; }
      [data-testid="stSidebar"] {
        background: #171922;
        border-right: 1px solid #30343d;
      }
      [data-testid="stChatInput"] {
        background: #1d2028;
        border-color: #30343d;
        box-shadow: none;
      }
      [data-testid="stChatInput"] textarea { color: var(--ink); }
      .topbar { background: #111318; border-bottom-color: #30343d; }
      .brand-name, .workspace-title { color: var(--ink); }
      .side-section { border-top-color: #30343d; }
      .side-label { color: var(--muted); }
      .new-chat, .document-row, .source-card, .empty-sources {
        background: #1d2028;
        border-color: #30343d;
      }
      .document-row strong { color: var(--ink); }
      .document-row span, .source-page, .source-excerpt,
      .composer-status, .empty-sources { color: var(--muted); }
      .source-count { background: #29294a; color: #a8afbd; }
      .source-card:hover { border-color: #4b5060; }
      .ks-topbar { background: #111318; border-bottom-color: #30343d; }
      .ks-brand { color: var(--ink); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


enable_web = render_sidebar()


header_left, header_right = st.columns([8.2, 1.8], vertical_alignment="center")
with header_left:
    st.markdown(
        """
        <div class="ks-topbar">
          <div class="ks-brand">
            <div class="ks-brand-mark">K</div>
            <span>Knowledge Studio</span>
            <span style="font-size:.75rem;font-weight:500;color:var(--ks-muted)">
              <span class="ks-status-dot"></span>Grounded workspace
            </span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with header_right:
    if st.button("⚙  Settings", use_container_width=True, key="header_settings"):
        settings_dialog()

_runtime_config = resolved_config()
_runtime_index = st.session_state.get("document_index")
_runtime_backend = (
    _runtime_index.spec.backend
    if _runtime_index is not None and getattr(_runtime_index, "spec", None) is not None
    else _runtime_config.embedding_provider
)
st.caption(
    f"chat: {_runtime_config.provider}/{_runtime_config.chat_model} | "
    f"embeddings: {_runtime_backend}"
)


# Shared source panel data (computed before columns so both columns can use it)
panel_sources = list(st.session_state.sources)
_active_source_message_id = st.session_state.active_sources_message_id
if _active_source_message_id:
    _active_message = next(
        (
            message
            for message in st.session_state.messages
            if message["id"] == _active_source_message_id
        ),
        None,
    )
    if _active_message is not None:
        panel_sources = list(_active_message.get("sources", []))

cited_indices: set[int] = set()
if _active_source_message_id:
    _active_message = next(
        (
            message
            for message in st.session_state.messages
            if message["id"] == _active_source_message_id
        ),
        None,
    )
    if _active_message is not None and _active_message.get("role") == "assistant":
        import re

        for match in re.finditer(r"\[(\d+)\]", _active_message.get("content", "")):
            number = int(match.group(1))
            if 1 <= number <= len(panel_sources):
                cited_indices.add(number - 1)

groups: dict[str, list[tuple[int, dict]]] = {}
for _idx, _source in enumerate(panel_sources):
    groups.setdefault(str(_source["source"]), []).append((_idx, _source))

chat_col, source_col = st.columns([8.2, 3.2], gap="large")

with chat_col:
    if st.session_state.pop("open_settings_from_chat", False):
        settings_dialog()

    regenerate_id = st.session_state.pop("regenerate_target", None)
    if regenerate_id:
        messages = list(st.session_state.messages)
        assistant_index = next(
            (index for index, message in enumerate(messages) if message["id"] == regenerate_id),
            None,
        )
        if assistant_index is not None:
            previous_user = next(
                (
                    message
                    for message in reversed(messages[:assistant_index])
                    if message["role"] == "user"
                ),
                None,
            )
            if previous_user:
                remove_message(regenerate_id)
                remove_message(previous_user["id"])
                st.session_state.pending_prompt = previous_user["content"]
                st.session_state.sources = []
        st.rerun()

    retry_question = st.session_state.pop("retry_target", None)
    if retry_question:
        for message in reversed(list(st.session_state.messages)):
            if message["role"] == "user":
                remove_message(message["id"])
                break
        st.session_state.pending_prompt = retry_question
        st.session_state.last_error = None
        st.session_state.sources = []
        st.rerun()

    if not st.session_state.messages:
        render_onboarding()
        documents_available = bool(st.session_state.get("documents"))
        render_suggestion_chips(documents_available)
    else:
        for message in st.session_state.messages:
            with st.chat_message("assistant" if message["role"] == "assistant" else "user"):
                if message["role"] == "assistant":
                    render_tool_timeline(message.get("tool_steps", []))
                    if message["content"] == "The uploaded documents don't contain enough information to answer that.":
                        not_found_card()
                    else:
                        render_answer(message["content"], message.get("sources", []))
                    render_message_actions(message)
                else:
                    st.markdown(html.escape(redact_text(message["content"])))

    if st.session_state.last_error:
        render_error_card(st.session_state.last_error)

    render_offline_warning()

    question_value = st.session_state.pending_prompt
    if question_value is None:
        placeholder, composer_disabled, composer_status = composer_placeholder()

        def stop_stream() -> None:
            st.session_state.stream_stop_requested = True

        question_value = st.chat_input(
            placeholder,
            key="main_chat_input",
            accept_file="multiple",
            file_type=["pdf", "txt", "md", "csv"],
            max_upload_size=20,
            disabled=st.session_state.is_streaming or composer_disabled,
            submit_mode="stop",
            on_submit=stop_stream,
        )
        st.markdown(
            f'<div class="ks-composer-status">{html.escape(composer_status)}</div>',
            unsafe_allow_html=True,
        )
        if composer_disabled and not st.session_state.api_keys.get(st.session_state.provider, ""):
            if st.button("Add key", key="composer_add_key", use_container_width=True):
                st.session_state.open_settings_from_chat = True
                st.rerun()
    else:
        st.session_state.pending_prompt = None

    if panel_sources:
        with st.expander("Sources", expanded=True, key="sources_mobile_expander"):
            st.markdown(
                f'<div class="ks-sources-header">'
                f'<strong>Sources</strong>'
                f'<span class="ks-sources-count">{len(panel_sources)}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            for doc_name, doc_sources in groups.items():
                st.markdown(f'<div class="ks-source-group-label">{html.escape(doc_name)}</div>', unsafe_allow_html=True)
                for global_idx, source in doc_sources:
                    is_cited = global_idx in cited_indices
                    card_cls = "ks-source-card cited" if is_cited else "ks-source-card"
                    page = source.get("page")
                    location = f"Page {page}" if page is not None else f"Chunk {doc_sources.index((global_idx, source)) + 1}"
                    excerpt_raw = str(source.get("excerpt", "")).replace("\n", " ").strip()
                    excerpt = html.escape(excerpt_raw)
                    source_name = html.escape(str(source["source"]))
                    safe_location = html.escape(location)
                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                          <div class="ks-source-row">
                            <span class="ks-source-badge">{global_idx + 1}</span>
                            <div class="ks-source-info">
                              <span class="ks-source-name">{source_name}</span>
                              <span class="ks-source-loc">{safe_location}</span>
                            </div>
                          </div>
                          <div class="ks-source-excerpt">
                            <details class="ks-source-details">
                              <summary>Show more</summary>
                              <div class="ks-source-excerpt-body">{excerpt}</div>
                            </details>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with st.expander("Copy excerpt", expanded=False):
                        st.code(excerpt_raw, language=None, wrap_lines=True)

    if question_value:
        if hasattr(question_value, "text"):
            question = safe_external_text(question_value.text)
            attached_files = getattr(question_value, "files", []) or []
        else:
            question = safe_external_text(str(question_value))
            attached_files = []

        for attached in attached_files:
            name = getattr(attached, "name", str(attached))
            if not any(document["name"] == name for document in st.session_state.documents):
                st.session_state.documents.append({
                    "name": name,
                    "type": Path(name).suffix.lower().lstrip(".") or "text",
                    "pages": None,
                    "chunks": None,
                    "state": "Queued",
                    "include": True,
                })

        add_message("user", question)
        with st.chat_message("user"):
            st.markdown(html.escape(question))

        with st.chat_message("assistant"):
            st.session_state.is_streaming = True
            st.session_state.stream_stop_requested = False
            st.session_state.last_error = None
            tool_steps: list[dict] = []
            answer = ""

            stage = "chat"
            config = None
            try:
                config = resolved_config()
                if config.provider == "openai":
                    required_key = config.openai_key
                elif config.provider == "gemini":
                    required_key = config.gemini_key
                else:
                    required_key = config.openrouter_key
                if not required_key:
                    raise StageError(
                        "chat",
                        "Open Settings and enter an API key to start.",
                        hint="Open Settings and add a key for the selected chat provider.",
                    )

                index = st.session_state.document_index
                rag_tool = None
                if index is not None:
                    selected_backend = st.session_state.get("embedding_backend", "auto")
                    if getattr(index, "spec", None) is None:
                        raise StageError(
                            "retrieval",
                            f"Index has no embedding metadata. {REBUILD_HINT}",
                            hint=REBUILD_HINT,
                        )
                    if selected_backend not in {"auto", index.spec.backend}:
                        raise StageError(
                            "retrieval",
                            f"Index uses {index.spec.backend} embeddings, not {selected_backend}. {REBUILD_HINT}",
                            hint=REBUILD_HINT,
                        )
                    stage = "retrieval"
                    retrieval_started = perf_counter()
                    try:
                        retrieved = index.retrieve(
                            question, k=int(st.session_state.get("doc_top_k", 5))
                        )
                    except Exception as exc:
                        raise StageError(
                            "retrieval", "Retrieval failed.", hint=REBUILD_HINT
                        ) from exc
                    stage = "chat"
                    st.session_state.sources = [
                        {
                            "source": safe_external_text(chunk.metadata.get("source", "unknown")),
                            "page": (chunk.metadata.get("page") + 1)
                            if chunk.metadata.get("page") is not None
                            else None,
                            "excerpt": safe_external_text(chunk.page_content),
                        }
                        for chunk in retrieved
                    ]
                    tool_steps.append({
                        "name": "Knowledge search",
                        "args": f"query: {question}",
                        "state": "done",
                        "duration_ms": elapsed_ms(retrieval_started),
                        "result": st.session_state.sources[0]["excerpt"] if st.session_state.sources else "No matching passages",
                    })

                web_tool = None
                web_step_started = None
                if enable_web:
                    web_step_started = perf_counter()
                    web_timeout = float(os.getenv("TOOL_TIMEOUT_WEB", "20"))
                    web_tool = StructuredTool.from_function(
                        func=lambda query: safe_external_text(
                            web_search(query, tavily_key=config.tavily_key, timeout=web_timeout)
                        ),
                        name="web_search",
                        description="Search the live web.",
                    )

                chat_model = st.session_state.get("chat_model_override")
                if chat_model is None:
                    chat_model = build_chat_model(config)

                if index is not None:
                    if not st.session_state.sources:
                        answer = "The uploaded documents don't contain enough information to answer that."
                        not_found_card()
                    else:
                        context = "\n\n".join(
                            f"[{number}] {source['source']}, "
                            f"{'p.' + str(source['page']) if source['page'] else 'chunk ' + str(number)}\n"
                            f"{source['excerpt']}"
                            for number, source in enumerate(st.session_state.sources, start=1)
                        )
                        from src.rag_agent_app.rag import SYSTEM_PROMPT as RAG_SYSTEM_PROMPT, format_answer
                        system = RAG_SYSTEM_PROMPT
                        prior = model_history(st.session_state.messages[:-1])
                        langchain_history = []
                        for prior_message in prior:
                            if prior_message["role"] == "user":
                                langchain_history.append(HumanMessage(content=prior_message["content"]))
                            else:
                                langchain_history.append(AIMessage(content=prior_message["content"]))
                        stream_messages = [
                            SystemMessage(content=system),
                            *langchain_history,
                            HumanMessage(content=f"Question: {question}\n\nContext:\n{context}"),
                        ]
                        skeleton = st.empty()
                        skeleton.markdown(
                            '<div class="ks-answer-skeleton"><span></span><span></span><span></span></div>',
                            unsafe_allow_html=True,
                        )
                        first_token_seen = [False]

                        def stream_answer():
                            count_api_request()
                            for chunk in chat_model.stream(stream_messages):
                                if st.session_state.stream_stop_requested:
                                    break
                                content = chunk.content
                                if isinstance(content, list):
                                    content = "".join(
                                        item.get("text", "") if isinstance(item, dict) else str(item)
                                        for item in content
                                    )
                                if isinstance(content, str) and content:
                                    if not first_token_seen[0]:
                                        skeleton.empty()
                                        first_token_seen[0] = True
                                    yield content

                        answer = st.write_stream(stream_answer())
                        if not answer:
                            answer = "The provider returned no response."
                        else:
                            from langchain_core.documents import Document as _Doc

                            retrieved_docs = [
                                _Doc(
                                    page_content=source["excerpt"],
                                    metadata={
                                        "source": source["source"],
                                        "location": (
                                            f"{source['source']}, p.{source['page']}"
                                            if source["page"]
                                            else f"{source['source']}, chunk {number}"
                                        ),
                                    },
                                )
                                for number, source in enumerate(st.session_state.sources, start=1)
                            ]
                            answer = format_answer(answer, retrieved_docs)
                else:
                    prior = model_history(st.session_state.messages[:-1])
                    skeleton = st.empty()
                    skeleton.markdown(
                        '<div class="ks-answer-skeleton"><span></span><span></span><span></span></div>',
                        unsafe_allow_html=True,
                    )
                    first_token_seen = [False]

                    def reveal() -> None:
                        if not first_token_seen[0]:
                            skeleton.empty()
                            first_token_seen[0] = True

                    def stream_agent():
                        from src.rag_agent_app.react import ReActLoop
                        from src.rag_agent_app.agent import REACT_SYSTEM_PROMPT
                        from src.rag_agent_app.tools import TOOL_FUNCTIONS

                        allowed = {"calculator", "local_file_reader"}
                        if st.session_state.get("enable_calculator", True):
                            allowed.add("calculator")
                        if not st.session_state.get("enable_file_reader", True):
                            allowed.discard("local_file_reader")
                        if web_tool is not None:
                            allowed.add("web_search")
                        tools = {name: TOOL_FUNCTIONS[name] for name in allowed if name in TOOL_FUNCTIONS}
                        if web_tool is not None:
                            tools["web_search"] = lambda query: str(web_tool.invoke(query))

                        class RequestCountingCallback(BaseCallbackHandler):
                            def on_llm_start(self, serialized, prompts, **kwargs) -> None:
                                count_api_request()

                        try:
                            executor = build_agent(chat_model, web_tool, rag_tool)
                            for event in executor.stream({
                                "input": safe_external_text(question),
                                "chat_history": prior,
                            }, config={"callbacks": [RequestCountingCallback()]}):
                                if st.session_state.stream_stop_requested:
                                    break
                                for step in event.get("steps", []) if isinstance(event, dict) else []:
                                    action = getattr(step, "action", None)
                                    if action is not None:
                                        tool_steps.append({
                                            "name": getattr(action, "tool", "tool"),
                                            "args": str(getattr(action, "tool_input", ""))[:120],
                                            "state": "done",
                                            "result": str(getattr(step, "observation", ""))[:300],
                                        })
                                output = event.get("output") if isinstance(event, dict) else None
                                if isinstance(output, str) and output:
                                    reveal()
                                    yield output
                            if first_token_seen[0]:
                                return
                            raise RuntimeError("native tool calling produced no output")
                        except ProviderDailyLimitError:
                            raise
                        except Exception:
                            loop = ReActLoop(
                                model=chat_model,
                                tools=tools,
                                system_prompt=REACT_SYSTEM_PROMPT,
                                max_steps=6,
                                tool_timeout=2.0,
                                count_request=count_api_request,
                            )

                            def record(text: str) -> None:
                                if text.startswith(("Thought:", "Action", "Observation:")):
                                    tool_steps.append({
                                        "name": "ReAct step",
                                        "args": text[:120],
                                        "state": "done",
                                        "result": "",
                                    })

                            answer_text = loop.run(safe_external_text(question), emit=record)
                            reveal()
                            for piece in answer_text.split(" "):
                                if st.session_state.stream_stop_requested:
                                    break
                                yield piece + " "

                    answer = st.write_stream(stream_agent())
                    if not answer:
                        answer = "The provider returned no response."

            except Exception as exc:
                if isinstance(exc, StageError):
                    title = provider_error_summary(
                        exc, exc.stage, getattr(config, "provider", "unknown"),
                        getattr(config, "chat_model", "unknown"),
                    )
                    hint = redact_secrets(exc.hint or "Check the settings and retry.")
                    code = exc.stage
                    auth = False
                else:
                    title, hint, code, auth = error_details(exc)
                    title = provider_error_summary(
                        exc, stage, getattr(config, "provider", "unknown"),
                        getattr(config, "chat_model", "unknown"),
                    )
                    code = f"{stage}: {code}" if code else stage
                st.session_state.last_error = {
                    "id": str(uuid4()),
                    "title": title,
                    "hint": hint,
                    "code": code,
                    "auth": auth,
                    "question": question,
                }
                st.session_state.sources = []
                render_error_card(st.session_state.last_error)
                answer = ""
            else:
                st.session_state.is_streaming = False
                if answer:
                    if web_step_started is not None:
                        tool_steps.append({
                            "name": "Web search",
                            "args": question,
                            "state": "done",
                            "duration_ms": elapsed_ms(web_step_started),
                            "result": "Live search completed",
                        })
                    if index is None and web_tool is None:
                        tool_steps.append({
                            "name": "General chat",
                            "args": question,
                            "state": "done",
                            "duration_ms": 0,
                            "result": "Model response",
                        })
                    add_message(
                        "assistant",
                        answer,
                        sources=list(st.session_state.sources),
                        tool_steps=tool_steps,
                    )
            finally:
                st.session_state.is_streaming = False
                st.session_state.stream_stop_requested = False


with source_col:
    st.markdown('<div class="source-panel">', unsafe_allow_html=True)
    collapse_label = "Collapse" if st.session_state.sources_expanded else "Expand"
    st.markdown(
        f'<div class="ks-sources-header">'
        f'<strong>Sources</strong>'
        f'<span class="ks-sources-count">{len(panel_sources)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    if st.button(
        collapse_label, key="sources_collapse_toggle", use_container_width=True
    ):
        st.session_state.sources_expanded = not st.session_state.sources_expanded
        st.rerun()

    panel_cls = "" if st.session_state.sources_expanded else "ks-sources-collapsed"
    st.markdown(f'<div class="{panel_cls}">', unsafe_allow_html=True)

    if panel_sources:
        for doc_name, doc_sources in groups.items():
            st.markdown('<div class="ks-source-group">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="ks-source-group-label">{html.escape(doc_name)}</div>',
                unsafe_allow_html=True,
            )
            for chunk_idx, (global_idx, source) in enumerate(doc_sources, start=1):
                is_cited = global_idx in cited_indices
                card_cls = "ks-source-card cited" if is_cited else "ks-source-card"

                page = source.get("page")
                if page is not None:
                    location = f"Page {page}"
                else:
                    location = f"Chunk {chunk_idx}"

                excerpt_raw = str(source.get("excerpt", "")).replace("\n", " ").strip()
                excerpt = html.escape(excerpt_raw)
                source_name = html.escape(str(source["source"]))
                safe_location = html.escape(location)

                relevance_pct = max(20, 100 - (global_idx * 15))

                st.markdown(
                    f"""
                    <div class="{card_cls}">
                      <div class="ks-source-row">
                        <span class="ks-source-badge">{global_idx + 1}</span>
                        <div class="ks-source-info">
                          <span class="ks-source-name">{source_name}</span>
                          <span class="ks-source-loc">{safe_location}</span>
                        </div>
                      </div>
                      <div class="ks-relevance"><div class="ks-relevance-fill" style="width: {relevance_pct}%"></div></div>
                      <div class="ks-source-excerpt">
                        <details class="ks-source-details">
                          <summary>Show more</summary>
                          <div class="ks-source-excerpt-body">{excerpt}</div>
                        </details>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("Copy excerpt", expanded=False):
                    st.code(excerpt_raw, language=None, wrap_lines=True)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="ks-empty-sources">Sources will appear here after retrieval.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

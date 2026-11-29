from __future__ import annotations

import html
import re
import base64
from time import perf_counter

import streamlit as st

from .state import update_message


SECRET_PATTERNS = (
    re.compile(r"sk-or-[A-Za-z0-9_-]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"Bearer\s+\S+", re.IGNORECASE),
)


def redact_text(value: object) -> str:
    text = str(value)
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def rendered_answer(answer: str, sources: list[dict]) -> str:
    escaped = html.escape(answer)
    source_count = len(sources)

    def replace_citation(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if 1 <= number <= source_count:
            return f'<span class="ks-citation">[{number}]</span>'
        return match.group(0)

    return re.sub(r"\[(\d+)\]", replace_citation, escaped)


def render_answer(answer: str, sources: list[dict]) -> None:
    st.markdown(
        rendered_answer(answer, sources),
        unsafe_allow_html=True,
    )


def render_tool_timeline(tool_steps: list[dict]) -> None:
    if not tool_steps:
        return
    expanded = any(step.get("state") == "running" for step in tool_steps)
    with st.expander("Tool activity", expanded=expanded):
        for step in tool_steps:
            state = step.get("state", "done")
            icon = "●" if state == "running" else ("✓" if state == "done" else "!")
            name = html.escape(redact_text(step.get("name", "Tool")))
            args = html.escape(redact_text(step.get("args", ""))[:120])
            duration = step.get("duration_ms")
            duration_text = f"{duration:.0f} ms" if isinstance(duration, (int, float)) else ""
            result = html.escape(redact_text(step.get("result", ""))[:300])
            st.markdown(
                f'<div class="ks-tool-step ks-tool-{html.escape(state)}">'
                f'<span class="ks-tool-icon">{icon}</span>'
                f'<strong>{name}</strong>'
                f'<span class="ks-tool-meta">{html.escape(duration_text)}</span>'
                f'<div class="ks-tool-args">{args}</div>'
                f'{f"<div class=\"ks-tool-result\">{result}</div>" if result else ""}'
                "</div>",
                unsafe_allow_html=True,
            )


def render_message_actions(message: dict) -> None:
    message_id = message["id"]
    answer = redact_text(message["content"])
    copy_payload = base64.b64encode(answer.encode("utf-8")).decode("ascii")
    st.markdown(
        f'<button id="copy-{html.escape(message_id)}" class="ks-action-copy" '
        f'data-copy="{html.escape(copy_payload)}" '
        'onclick="navigator.clipboard.writeText(decodeURIComponent(escape(window.atob(this.dataset.copy))))">'
        "Copy</button>",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    with c1:
        if st.button("Regenerate", key=f"regenerate-{message_id}", use_container_width=True):
            st.session_state.regenerate_target = message_id
            st.rerun()
    with c2:
        if st.button(
            "👍",
            key=f"thumb-up-{message_id}",
            use_container_width=True,
            type="primary" if message.get("feedback") == "up" else "tertiary",
        ):
            update_message(message_id, feedback="up")
            st.rerun()
    with c3:
        if st.button(
            "👎",
            key=f"thumb-down-{message_id}",
            use_container_width=True,
            type="primary" if message.get("feedback") == "down" else "tertiary",
        ):
            update_message(message_id, feedback="down")
            st.rerun()
    with c4:
        if st.button("Show sources", key=f"sources-{message_id}", use_container_width=True):
            st.session_state.active_sources_message_id = message_id
            st.rerun()


def not_found_card() -> None:
    st.markdown(
        '<div class="ks-not-found"><strong>Not found in your documents</strong>'
        "<span>No indexed passage was relevant enough to answer this question.</span></div>",
        unsafe_allow_html=True,
    )


def error_details(exc: Exception) -> tuple[str, str, str, bool]:
    status = getattr(exc, "status_code", None)
    name = exc.__class__.__name__
    text = str(exc)
    if isinstance(exc, TimeoutError) or name in {"APITimeoutError", "ReadTimeout"}:
        return "Request timed out", "The provider took too long to respond. Retry when the connection is ready.", "timeout", False
    if name in {"AuthenticationError", "ConfigError"} or status == 401 or "401" in text:
        return "Authentication rejected", "Check the provider key and try again.", "401", True
    if status == 402 or "402" in text:
        return "Credits or quota required", "Add provider credits or choose another model.", "402", True
    if name in {"NotFoundError"} or status == 404 or "404" in text:
        return "Model unavailable", "The selected model or endpoint was not found.", "404", False
    if name in {"RateLimitError", "ResourceExhausted"} or status == 429 or "429" in text:
        return "Rate limit reached", "Wait briefly, then retry.", "429", False
    if name in {"APIConnectionError", "ConnectionError", "ConnectError"}:
        return "Connection failed", "Check the network or proxy and retry.", "timeout", False
    return "Request could not be completed", "Review the settings and retry.", "error", False


def render_error_card(error: dict) -> None:
    title = html.escape(str(error.get("title", "Request could not be completed")))
    hint = html.escape(str(error.get("hint", "Retry or review settings.")))
    code = html.escape(str(error.get("code", "error")))
    st.markdown(
        f'<div class="ks-error-card"><div><strong>{title}</strong>'
        f'<span class="ks-error-code">{code}</span></div><p>{hint}</p></div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Retry", key=f"retry-error-{error['id']}", use_container_width=True):
            st.session_state.retry_target = error["question"]
            st.rerun()
    with c2:
        if error.get("auth"):
            if st.button("Open settings", key=f"open-settings-{error['id']}", use_container_width=True):
                st.session_state.open_settings_from_chat = True
                st.rerun()


def composer_placeholder() -> tuple[str, bool, str]:
    provider_key = st.session_state.api_keys.get(st.session_state.provider, "")
    if not provider_key:
        return "Add an API key to start chatting", True, "Add a provider key in Settings."
    if st.session_state.get("indexing_progress", 0.0) > 0 and st.session_state.get("indexing_progress", 0.0) < 1.0:
        return "Indexing documents… web and calculator still available", False, "Indexing in progress."
    if st.session_state.document_index is not None:
        return "Ask about your indexed documents...", False, "Document search is ready."
    if st.session_state.enable_web:
        return "Ask a question or search the web...", False, "Web search is on."
    return "Ask a question...", False, "General chat is ready."


def render_offline_warning() -> None:
    warning = st.session_state.get("offline_warning")
    if not warning:
        return
    st.markdown(
        f'<div class="ks-warning-chip">'
        f'<span>⚠</span>{html.escape(warning)}</div>',
        unsafe_allow_html=True,
    )


def render_onboarding() -> None:
    onboarding = st.session_state.get("onboarding", {"key": False, "upload": False, "ask": False})
    provider_key = bool(st.session_state.api_keys.get(st.session_state.provider, ""))
    has_documents = bool(st.session_state.get("documents"))
    has_messages = bool(st.session_state.get("messages"))

    if provider_key:
        onboarding["key"] = True
    if has_documents:
        onboarding["upload"] = True
    if has_messages:
        onboarding["ask"] = True
    st.session_state.onboarding = onboarding

    steps = [
        ("key", "Add key", "Enter a provider key in Settings."),
        ("upload", "Upload document", "Add a PDF, TXT, MD, or CSV file."),
        ("ask", "Ask", "Ask a question about your documents."),
    ]

    st.markdown('<div class="ks-onboarding">', unsafe_allow_html=True)
    st.markdown('<strong>Get started</strong>', unsafe_allow_html=True)
    st.markdown('<div class="ks-onboarding-steps">', unsafe_allow_html=True)
    for key, label, hint in steps:
        done = onboarding.get(key, False)
        dot = "✓" if done else str(steps.index((key, label, hint)) + 1)
        cls = "ks-onboarding-step done" if done else "ks-onboarding-step"
        st.markdown(
            f'<div class="{cls}">'
            f'<span class="ks-step-dot">{dot}</span>'
            f'<span>{html.escape(label)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    next_step = next((k for k, _, _ in steps if not onboarding.get(k, False)), None)
    if next_step == "key":
        hint = "Add a provider key in Settings to begin."
        button_label = "Add key"
        button_key = "onboarding_add_key"
    elif next_step == "upload":
        hint = "Upload a document in the sidebar to build your index."
        button_label = "Upload document"
        button_key = "onboarding_upload"
    elif next_step == "ask":
        hint = "Ask your first question in the chat box below."
        button_label = "Ask a question"
        button_key = "onboarding_ask"
    else:
        hint = "All set! Ask a question to get started."
        button_label = None
        button_key = None

    if hint:
        st.markdown(f'<p style="font-size:0.74rem;color:var(--ks-muted);margin:8px 0 0;">{html.escape(hint)}</p>', unsafe_allow_html=True)
    if button_label:
        if st.button(button_label, key=button_key, use_container_width=True):
            if next_step == "key":
                st.session_state.open_settings_from_chat = True
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


def render_suggestion_chips(documents_available: bool) -> None:
    if documents_available:
        chips = [
            "Summarize the document",
            "Find key definitions",
            "Extract important numbers",
            "What should I know?",
        ]
    else:
        chips = [
            "Add a document first",
            "Ask a general question",
            "Try web search",
            "Open Settings",
        ]
    st.markdown('<div class="ks-chips">', unsafe_allow_html=True)
    for chip in chips:
        if st.button(chip, key=f"chip_{html.escape(chip).replace(' ', '_')}", use_container_width=True):
            st.session_state.pending_prompt = chip
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


def elapsed_ms(started: float) -> float:
    return (perf_counter() - started) * 1000

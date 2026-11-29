from pathlib import Path

from rag_agent_app.ui.styles import knowledge_studio_css
from rag_agent_app.ui.state import auto_title


ROOT = Path(__file__).resolve().parents[1]


def test_ui_css_keeps_sidebar_toggle_visible():
    css = knowledge_studio_css()
    assert "stHeader" in css
    assert "visibility: hidden" not in css


def test_auto_title_is_bounded():
    assert len(auto_title("a" * 100)) == 43


def test_mobile_css_stacks_columns():
    css = knowledge_studio_css()
    assert "flex-wrap: wrap" in css
    assert "flex: 1 1 100%" in css


def test_phase3_css_includes_streaming_and_actions():
    css = knowledge_studio_css()
    assert "ks-answer-skeleton" in css
    assert "ks-citation" in css
    assert "ks-error-card" in css


def test_ui_shows_session_request_counter():
    source = (ROOT / "src" / "rag_agent_app" / "ui" / "sidebar.py").read_text(encoding="utf-8")
    assert "Requests this session:" in source
    assert "api_requests" in (ROOT / "src" / "rag_agent_app" / "ui" / "state.py").read_text(encoding="utf-8")


def test_ui_counts_request_and_disables_daily_limit_retry():
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "count_request=count_api_request" in app_source
    assert "except ProviderDailyLimitError:" in app_source
    assert "max_steps=6" in app_source

from rag_agent_app.ui.styles import knowledge_studio_css
from rag_agent_app.ui.state import auto_title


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

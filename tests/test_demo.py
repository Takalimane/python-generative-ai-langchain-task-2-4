from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from rag_agent_app.demo import DEMO_ENV, demo_enabled, seed_demo_state


ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"


def test_demo_flag_is_off_unless_explicit(monkeypatch):
    monkeypatch.delenv(DEMO_ENV, raising=False)
    assert demo_enabled() is False
    monkeypatch.setenv(DEMO_ENV, "1")
    assert demo_enabled() is True
    monkeypatch.setenv(DEMO_ENV, "true")
    assert demo_enabled() is False


def test_demo_state_refused_without_env(monkeypatch):
    monkeypatch.delenv(DEMO_ENV, raising=False)
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.query_params["demo_state"] = "onboarding"
    app.run()

    errors = " ".join(element.value for element in app.error)
    assert "Demo state refused" in errors
    assert "KS_DEMO=1" in errors


def test_demo_state_seeds_offline_fake_state(monkeypatch):
    monkeypatch.setenv(DEMO_ENV, "1")
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.query_params["demo_state"] = "chat-answer-citations"
    app.run()

    assert "Grounded answer" in " ".join(element.value for element in app.markdown)
    assert app.session_state["api_requests"] == 0
    assert not any(app.session_state["api_keys"].values())
    assert app.session_state["chat_model_override"].__class__.__name__ == "DemoChatModel"


def test_demo_seed_never_writes_real_index_paths():
    source = (ROOT / "src" / "rag_agent_app" / "demo.py").read_text(encoding="utf-8")
    assert ".save(" not in source
    assert "INDEX_DIR" not in source

    target = Path("data") / "index"
    before = (
        sorted(path.name for path in target.rglob("*"))
        if target.exists()
        else []
    )
    state = {}
    seed_demo_state("chat-answer-citations", state)
    after = sorted(path.name for path in target.rglob("*")) if target.exists() else []

    assert before == after
    assert state["document_index"].spec.backend == "local"

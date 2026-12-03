from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import warnings

from langchain_community.document_loaders import PyPDFLoader

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_secret_scan_detects_realistic_keys(tmp_path):
    scan = load_script("scan_secrets")
    (tmp_path / "app.py").write_text(
        "KEY = 'sk-or-v1-" + "a" * 64 + "'\n",
        encoding="utf-8",
    )
    findings = scan.scan_directory(tmp_path)
    assert any("app.py:1: openrouter" in finding for finding in findings)


def test_secret_scan_detects_unredacted_ids_and_headers(tmp_path):
    scan = load_script("scan_secrets")
    target = tmp_path / "report.md"
    target.write_text(
        'user_id="user-8f3a1c2d4e5b" request_id="req-8f3a1c2d4e5b" '
        'metadata={"limit":50,"remaining":0} Authorization: Bearer '
        + "abc123def4567890",
        encoding="utf-8",
    )
    findings = scan.scan_directory(tmp_path)
    labels = {finding.split(": ")[-1] for finding in findings}
    assert {"user_id", "request_id", "metadata", "bearer"} <= labels

    target.write_text(
        "user_id=[REDACTED] request_id=[REDACTED] metadata=[REDACTED] "
        "Authorization: [REDACTED]",
        encoding="utf-8",
    )
    assert scan.scan_directory(tmp_path) == []


def test_secret_scan_ignores_local_env_and_placeholders(tmp_path):
    scan = load_script("scan_secrets")
    (tmp_path / ".env").write_text(
        "OPENROUTER_API_KEY=sk-or-v1-" + "a" * 64 + "\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "GEMINI_API_KEY=your_key\nTAVILY_API_KEY=your_tavily_key\n",
        encoding="utf-8",
    )
    assert scan.scan_directory(tmp_path) == []


def test_generated_sample_pdf_loads_without_warnings(tmp_path, caplog):
    generator = load_script("generate_sample_pdf")
    data = generator.build_pdf()
    committed = ROOT / "examples" / "sample.pdf"
    assert committed.read_bytes() == data

    target = tmp_path / "sample.pdf"
    target.write_bytes(data)
    caplog.set_level(logging.WARNING, logger="pypdf")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        documents = PyPDFLoader(str(target)).load()

    assert len(documents) == 3
    assert not caplog.records
    assert not caught


def test_required_local_artifacts_are_ignored():
    entries = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {".agents/", ".claude/", ".venv/", "data/", ".env", "checkpoint.md"} <= entries


def test_real_run_docs_are_valid():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_lower = readme.lower()
    assert "docs/real_run_agent.md" in readme_lower
    assert "docs/real_run_rag.md" in readme_lower
    assert "to be generated" not in readme_lower

    forbidden = ("user_id", "user_3", "sk-or-", "tvly-", "AIza", "Bearer")
    for name, required in (
        ("real_run_agent.md", "Final Answer"),
        ("real_run_rag.md", "sample.pdf"),
    ):
        path = ROOT / "docs" / name
        assert path.exists()
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text
        assert required in text


def test_agent_transcript_is_labeled_as_offline_fake_demo():
    text = (ROOT / "docs" / "agent_transcript.md").read_text(encoding="utf-8").lower()
    assert "offline demo" in text
    assert "fake model" in text


def test_preflight_script_exists():
    assert (ROOT / "scripts" / "preflight_all.py").is_file()


def test_preflight_all_runs_secret_scan_before_tests(monkeypatch, capsys):
    preflight = load_script("preflight_all")
    seen: list[str] = []

    def fake_run_check(label: str, command: list[str], root: Path = ROOT) -> bool:
        seen.append(label)
        return True

    monkeypatch.setattr(preflight, "run_check", fake_run_check)
    assert preflight.main([]) == 0
    assert seen == ["Secret scan", "Tests"]
    assert "Preflight: OK" in capsys.readouterr().out

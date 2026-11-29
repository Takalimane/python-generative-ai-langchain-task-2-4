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

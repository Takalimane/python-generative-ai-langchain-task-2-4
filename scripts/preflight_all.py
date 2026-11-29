from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
WEB_CHECK = (
    "from rag_agent_app.tools import web_search; "
    "result = web_search('Python 3.13 release date', timeout=12); "
    "assert result.startswith(('ddgs:', 'tavily:')); "
    "print(result[:200])"
)


def run_check(label: str, command: list[str], root: Path = ROOT) -> bool:
    print(f"\n== {label} ==")
    completed = subprocess.run(command, cwd=root)
    if completed.returncode:
        print(f"{label}: FAILED ({completed.returncode})")
        return False
    print(f"{label}: OK")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all local preflight checks")
    parser.add_argument("--web", action="store_true", help="Include a live web search check")
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest")
    args = parser.parse_args(argv)

    checks: list[tuple[str, list[str]]] = [
        ("Secret scan", [PYTHON, str(ROOT / "scripts" / "scan_secrets.py")]),
        ("Tests", [PYTHON, "-m", "pytest", "-o", "addopts=", "-q"]),
    ]
    if args.web:
        checks.append(("Web backend", [PYTHON, "-X", "utf8", "-c", WEB_CHECK]))

    for label, command in checks:
        if label == "Tests" and args.skip_tests:
            continue
        if not run_check(label, command):
            return 1

    print("\nPreflight: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

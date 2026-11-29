from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PATTERNS = {
    "openrouter": re.compile(r"sk-or-[A-Za-z0-9_-]{20,}"),
    "openai": re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "gemini": re.compile(r"AIza[A-Za-z0-9_-]{35}"),
    "tavily": re.compile(r"tvly-[A-Za-z0-9_-]{16,}"),
    "bearer": re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----"),
}
REDACTION_PATTERNS = {
    "user_id": re.compile(
        r"(?i)\buser[_-]?id[\"']?\s*[:=]\s*[\"']?user-[A-Za-z0-9_-]{8,}"
    ),
    "request_id": re.compile(
        r"(?i)\brequest[_-]?id[\"']?\s*[:=]\s*[\"']?req-[A-Za-z0-9_-]{8,}"
    ),
    "metadata": re.compile(r"(?i)\bmetadata\s*[:=]\s*\{[^{}\n]{20,}\}"),
    "header": re.compile(
        r"(?i)\b(authorization|api[-_]?key|x[-_]?api[-_]?key|cookie|set[-_]?cookie)"
        r"\s*[:=]\s*(?!\[REDACTED\])[^\s,;]{8,}"
    ),
}
EXCLUDED_DIRS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "agent-runs",
    "data",
    "node_modules",
}
REDACTION_EXCLUDED_DIRS = EXCLUDED_DIRS | {"tests"}
SCAN_SUFFIXES = {
    "",
    ".cfg",
    ".css",
    ".example",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".ts",
    ".txt",
    ".yaml",
    ".yml",
}


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
            continue
        if path.name.startswith(".env") and path.name != ".env.example":
            continue
        if path.suffix not in SCAN_SUFFIXES:
            continue
        yield path


def scan_directory(root: Path) -> list[str]:
    findings: list[str] = []
    for path in iter_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(root)
        skip_redaction = any(
            part in REDACTION_EXCLUDED_DIRS for part in relative.parts[:-1]
        )
        patterns = PATTERNS if skip_redaction else {**PATTERNS, **REDACTION_PATTERNS}
        for number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in patterns.items():
                if pattern.search(line):
                    findings.append(f"{relative.as_posix()}:{number}: {label}")
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan tracked project text for API keys")
    parser.add_argument("--root", default=".", help="Project root to scan")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    file_count = sum(1 for _ in iter_files(root))
    findings = scan_directory(root)
    if findings:
        print(f"Secret scan: {len(findings)} possible secret(s) found")
        for finding in findings:
            print(f"  {finding}")
        return 1
    print(f"Secret scan: {file_count} files checked, no secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main())

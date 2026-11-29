"""Script wrapper for the console agent."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag_agent_app.agent_cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

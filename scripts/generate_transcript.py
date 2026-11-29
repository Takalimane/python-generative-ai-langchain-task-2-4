"""Generate a fully offline, redacted console transcript for docs/.

Uses a scripted fake model so no API key or network access is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_agent_app.react import ReActLoop
from rag_agent_app.tools import TOOL_FUNCTIONS


class FakeModel:
    def __init__(self) -> None:
        self.index = 0

    def invoke(self, messages):
        replies = [
            "Thought: I need the release date, so I'll search the web.\n"
            "Action: web_search\nAction Input: Python 3.12 release date",
            "Thought: I have the date. I'll do the arithmetic with the calculator.\n"
            "Action: calculator\nAction Input: 365 - 30",
            "Thought: Now I'll read the local notes.\n"
            "Action: local_file_reader\nAction Input: notes.txt",
            "Final Answer: Python 3.12 was released on 2023-10-02; about 335 days passed. "
            "The workspace notes say: this workspace contains text files that the local "
            "file reader is permitted to access. Do not place API keys or secrets here.",
        ]
        reply = replies[self.index]
        self.index += 1
        return type("Response", (), {"content": reply})()


def main() -> None:
    tools = dict(TOOL_FUNCTIONS)
    tools["web_search"] = lambda query: (
        "Python 3.12.0 was released on 2023-10-02 (official python.org release notes)."
    )
    loop = ReActLoop(
        model=FakeModel(),
        tools=tools,
        system_prompt="Use tools one at a time, then give Final Answer.",
        max_steps=8,
        tool_timeout=2.0,
        observation_chars=400,
    )

    lines: list[str] = [
        "$ python -m rag_agent_app.agent_cli --ask \"Search the latest stable Python version, compute how many days since 3.12 was released, then read workspace/notes.txt and summarise it.\" --no-color",
        "",
    ]

    def emit(text: str) -> None:
        lines.append(text)

    answer = loop.run("compound demo query", emit=emit)
    lines.append(f"Final Answer: {answer}")

    target = Path(__file__).resolve().parents[1] / "docs" / "agent_transcript.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Tool selection on a compound query with a fully scripted model."""

from __future__ import annotations

from rag_agent_app.agent import REACT_SYSTEM_PROMPT, build_react_loop
from rag_agent_app.react import ReActLoop


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, messages):
        return type("Response", (), {"content": self.replies.pop(0)})()


def test_compound_query_selects_three_tools_in_order():
    model = ScriptedModel([
        "Thought: find release date\nAction: web_search\nAction Input: python 3.12 release",
        "Thought: compute days\nAction: calculator\nAction Input: 365 - 30",
        "Thought: read notes\nAction: local_file_reader\nAction Input: notes.txt",
        "Final Answer: 335 days and notes summarised",
    ])
    loop = ReActLoop(
        model,
        {
            "web_search": lambda q: "released 2023-10-02",
            "calculator": lambda q: "335",
            "local_file_reader": lambda q: "notes text",
        },
        REACT_SYSTEM_PROMPT,
    )
    answer = loop.run("search, compute, then read")
    assert answer.startswith("335 days")
    assert [step.action for step in loop.steps] == [
        "web_search",
        "calculator",
        "local_file_reader",
    ]
    assert loop.steps[0].observation == "released 2023-10-02"


def test_build_react_loop_uses_own_prompt_without_hub():
    model = ScriptedModel(["Final Answer: ok"])
    loop = build_react_loop(model, max_steps=2, tool_timeout=1)
    assert "Final Answer" in loop.system_prompt
    assert "LangChain Hub" not in loop.system_prompt
    assert "hub://" not in loop.system_prompt
    assert loop.run("q") == "ok"


def test_react_prompt_has_few_shot_and_one_action_instruction():
    assert "Worked example" in REACT_SYSTEM_PROMPT
    assert "exactly one Action per turn" in REACT_SYSTEM_PROMPT
    assert "STOP and wait" in REACT_SYSTEM_PROMPT
    assert "Action Input: 17*23" in REACT_SYSTEM_PROMPT
    assert "Observation: 391" in REACT_SYSTEM_PROMPT


def test_build_react_loop_defaults_to_eight_steps():
    loop = build_react_loop(ScriptedModel(["Final Answer: ok"]), tool_timeout=1)
    assert loop.max_steps == 8

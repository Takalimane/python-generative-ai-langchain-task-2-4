"""Offline tests for the ReAct parser and loop."""

from __future__ import annotations

import pytest

from rag_agent_app.react import (
    FINAL_TOKEN,
    PARSE_RETRY_HINT,
    ReActLoop,
    parse_react_step,
)


class ScriptedModel:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def invoke(self, messages):
        self.seen.append(list(messages))
        return type("Response", (), {"content": self.replies.pop(0) if self.replies else ""})()


def test_parse_valid_action_step():
    step = parse_react_step(
        "Thought: I need the sum.\nAction: calculator\nAction Input: 2 + 3"
    )
    assert step.thought == "I need the sum."
    assert step.action == "calculator"
    assert step.action_input == "2 + 3"
    assert not step.is_final


def test_parse_final_answer_with_quotes_and_code_fence():
    step = parse_react_step(f'{FINAL_TOKEN} "Done"')
    assert step.is_final and step.final_answer == '"Done"'
    step = parse_react_step("```\nFinal Answer: Clean result\n```")
    assert step.is_final


def test_parse_malformed_step_returns_empty():
    step = parse_react_step("just some free text")
    assert not step.is_final
    assert step.action == ""


def test_retry_hint_on_malformed_then_final():
    model = ScriptedModel([
        "I will guess",
        "Thought: retry\nAction: calculator\nAction Input: 6 * 7",
        f"{FINAL_TOKEN} 42",
    ])
    events: list[str] = []
    loop = ReActLoop(model, {"calculator": lambda value: str(eval(value))}, "system", max_steps=5)
    answer = loop.run("what is 6*7", emit=events.append)
    assert answer == "42"
    assert any("Invalid format" in event for event in events)
    assert any("Observation: 42" in event for event in events)


def test_max_steps_cap():
    model = ScriptedModel([
        "Thought: loop\nAction: calculator\nAction Input: 1+1"
    ] * 4)
    events: list[str] = []
    loop = ReActLoop(model, {"calculator": lambda value: "2"}, "system", max_steps=3)
    answer = loop.run("loop", emit=events.append)
    assert "step limit" in answer.lower()
    assert len([event for event in events if event.startswith("Action:")]) == 3


def test_observations_are_redacted_and_truncated():
    secret = "sk-or-" + "a" * 30
    model = ScriptedModel([
        "Thought: read\nAction: local_file_reader\nAction Input: notes.txt",
        f"{FINAL_TOKEN} done",
    ])
    events: list[str] = []
    loop = ReActLoop(
        model,
        {"local_file_reader": lambda value: f"key={secret} padding " * 40},
        "system",
        tool_timeout=1,
    )
    loop.run("read", emit=events.append)
    observation = next(event for event in events if event.startswith("Observation:"))
    assert "[REDACTED]" in observation
    assert secret not in observation
    assert "[truncated]" in observation


def test_unknown_tool_is_graceful():
    model = ScriptedModel([
        "Thought: try\nAction: nonexistent\nAction Input: x",
        f"{FINAL_TOKEN} finished",
    ])
    loop = ReActLoop(model, {}, "system")
    assert loop.run("q").endswith("finished")
    assert loop.steps[0].observation.startswith("Unknown tool")


def test_tool_timeout_returns_graceful_error():
    import time

    def slow(_):
        time.sleep(0.3)
        return "late"

    model = ScriptedModel([
        "Thought: slow\nAction: calculator\nAction Input: slow",
        f"{FINAL_TOKEN} done",
    ])
    loop = ReActLoop(model, {"calculator": slow}, "system", tool_timeout=0.05)
    assert loop.run("q") == "done"
    assert "timed out" in loop.steps[0].observation


@pytest.mark.parametrize("text", [PARSE_RETRY_HINT, "Thought: x"])
def test_parse_never_raises(text):
    assert isinstance(parse_react_step(text).action, str)

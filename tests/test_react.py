"""Offline tests for the ReAct parser and loop."""

from __future__ import annotations

import pytest

from rag_agent_app.agent import REACT_SYSTEM_PROMPT
from rag_agent_app.diagnostics import ProviderDailyLimitError
from rag_agent_app.react import (
    FINAL_NUDGE,
    FINAL_TOKEN,
    PARSE_RETRY_HINT,
    STOP_SEQUENCES,
    ReActLoop,
    parse_react_step,
    strip_model_invented_observations,
)


class ScriptedModel:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []
        self.stops: list[list[str] | None] = []

    def invoke(self, messages, stop=None):
        self.seen.append(list(messages))
        self.stops.append(stop)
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
    loop = ReActLoop(
        model,
        {"calculator": slow},
        "system",
        tool_timeouts={"calculator": 0.05},
    )
    assert loop.run("q") == "done"
    assert "timed out" in loop.steps[0].observation


@pytest.mark.parametrize("text", [PARSE_RETRY_HINT, "Thought: x"])
def test_parse_never_raises(text):
    assert isinstance(parse_react_step(text).action, str)


EXACT_TRANSCRIPT = (
    "Thought: I need to calculate the product first.\n"
    "Action: calculator\n"
    "Action Input: 17*23\n"
    "Observation: I think the answer is 391\n"
    "Thought: Now I will read the notes.\n"
    "Action: local_file_reader\n"
    "Action Input: workspace/notes.txt\n"
    "Observation: Error: file not found\n"
    "Final Answer: 391"
)


def test_stop_sequences_are_passed_to_supported_models():
    model = ScriptedModel([f"{FINAL_TOKEN} ok"])
    loop = ReActLoop(model, {}, "system")
    assert loop.run("q") == "ok"
    assert model.stops[0] == STOP_SEQUENCES


def test_model_invented_observations_are_cut_before_parsing():
    cleaned = strip_model_invented_observations(EXACT_TRANSCRIPT)
    assert "I think the answer" not in cleaned
    assert "Final Answer" not in cleaned
    step = parse_react_step(EXACT_TRANSCRIPT)
    assert step.action == "calculator"
    assert step.action_input == "17*23"
    assert step.final_answer is None


def test_action_input_uses_first_line_only_and_strips_wrappers():
    step = parse_react_step(
        "Thought: use it\nAction: calculator\nAction Input: `17*23=`\n"
        "extra junk\nFinal Answer: invented"
    )
    assert step.action_input == "17*23"
    assert step.final_answer is None


def test_leaked_markup_transcript_is_parsed_without_junk():
    step = parse_react_step(
        "Thought: read notes\n"
        "Action: local_file_reader\n"
        "Action Input: notes.txt</arg_value>Thought: stray thought"
        "<tool_call>junk</tool_call>"
    )
    assert step.thought == "read notes"
    assert step.action == "local_file_reader"
    assert step.action_input == "notes.txt"
    assert step.final_answer is None


def test_web_prompt_prefers_authoritative_sources_and_urls():
    assert "python.org" in REACT_SYSTEM_PROMPT
    assert "cite the source URL in the Final Answer" in REACT_SYSTEM_PROMPT


def test_daily_limit_stops_react_loop_without_retry():
    class DailyLimitError(Exception):
        status_code = 429

        def __init__(self) -> None:
            super().__init__("free-models-per-day")

    class DailyModel:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, messages, stop=None):
            self.calls += 1
            raise DailyLimitError()

    model = DailyModel()
    loop = ReActLoop(model, {"calculator": lambda value: "4"}, "system", max_steps=6)
    with pytest.raises(ProviderDailyLimitError):
        loop.run("q")
    assert model.calls == 1


def test_request_counter_counts_each_model_call():
    calls: list[int] = []

    def count():
        calls.append(1)

    model = ScriptedModel([
        "Thought: calc\nAction: calculator\nAction Input: 2+2",
        f"{FINAL_TOKEN} 4",
    ])
    loop = ReActLoop(
        model,
        {"calculator": lambda value: "4"},
        "system",
        max_steps=2,
        count_request=count,
    )
    assert loop.run("q") == "4"
    assert len(calls) == 2


def test_exact_openrouter_transcript_regression_prints_only_real_observations():
    tool_inputs: list[str] = []
    model = ScriptedModel([
        EXACT_TRANSCRIPT,
        "Thought: read notes\nAction: local_file_reader\n"
        "Action Input: workspace/notes.txt\nObservation: invented\nFinal Answer: invented",
        f"{FINAL_TOKEN} notes loaded",
    ])
    events: list[str] = []
    loop = ReActLoop(
        model,
        {
            "calculator": lambda value: tool_inputs.append(value) or "391",
            "local_file_reader": lambda value: tool_inputs.append(value) or "notes loaded",
        },
        "system",
        max_steps=4,
    )
    assert loop.run("compute and read", emit=events.append) == "notes loaded"
    assert tool_inputs == ["17*23", "workspace/notes.txt"]
    printable = [event for event in events if event.startswith("Observation:")]
    assert printable == ["Observation: 391", "Observation: notes loaded"]
    assert not any("invented" in event for event in events)


def test_repeated_identical_tool_call_nudges_without_calling_twice():
    calls: list[str] = []
    model = ScriptedModel([
        "Thought: compute\nAction: calculator\nAction Input: 2+2",
        "Thought: compute again\nAction: calculator\nAction Input: 2+2",
        f"{FINAL_TOKEN} 4",
    ])
    events: list[str] = []
    loop = ReActLoop(
        model,
        {"calculator": lambda value: calls.append(value) or "4"},
        "system",
        max_steps=4,
    )
    assert loop.run("q", emit=events.append) == "4"
    assert calls == ["2+2"]
    assert "already tried" in loop.steps[1].observation
    assert any("already tried" in event for event in events)


def test_successful_observation_nudges_toward_final_answer():
    model = ScriptedModel([
        "Thought: compute\nAction: calculator\nAction Input: 6*7",
        f"{FINAL_TOKEN} 42",
    ])
    loop = ReActLoop(model, {"calculator": lambda value: "42"}, "system", max_steps=3)
    assert loop.run("q") == "42"
    assert any(
        any(message.get("content") == FINAL_NUDGE for message in turn)
        for turn in model.seen
    )


def test_step_limit_returns_best_partial_answer():
    model = ScriptedModel([
        "Thought: compute\nAction: calculator\nAction Input: 8*8"
    ] * 3)
    events: list[str] = []
    loop = ReActLoop(
        model,
        {"calculator": lambda value: "64"},
        "system",
        max_steps=2,
    )
    answer = loop.run("q", emit=events.append)
    assert answer.lower().startswith("step limit")
    assert "64" in answer
    assert any("Step limit" in event for event in events)


def test_per_tool_timeouts_are_honoured(monkeypatch):
    import rag_agent_app.react as react

    monkeypatch.delenv("TOOL_TIMEOUT_WEB", raising=False)
    seen: list[tuple[str, float]] = []
    monkeypatch.setattr(
        react,
        "run_tool",
        lambda tool, value, timeout: seen.append((value, timeout)) or "ok",
    )
    model = ScriptedModel([
        "Thought: calc\nAction: calculator\nAction Input: 1+1",
        "Thought: read\nAction: local_file_reader\nAction Input: notes.txt",
        "Thought: search\nAction: web_search\nAction Input: python",
        f"{FINAL_TOKEN} done",
    ])
    loop = ReActLoop(
        model,
        {
            "calculator": lambda value: "2",
            "local_file_reader": lambda value: "notes",
            "web_search": lambda value: "results",
        },
        "system",
        max_steps=4,
    )
    assert loop.run("q") == "done"
    assert seen == [
        ("1+1", 2.0),
        ("notes.txt", 5.0),
        ("python", 20.0),
    ]


def test_system_date_is_injected_from_system_clock_or_override():
    model = ScriptedModel([f"{FINAL_TOKEN} ok"])
    loop = ReActLoop(model, {}, "system", today="2026-11-29")
    loop.run("q")
    assert "2026-11-29" in model.seen[0][0]["content"]
    assert "Current date (system clock)" in model.seen[0][0]["content"]


def test_web_timeout_is_configurable_from_env(monkeypatch):
    import rag_agent_app.react as react

    monkeypatch.setenv("TOOL_TIMEOUT_WEB", "7.5")
    seen: list[float] = []
    monkeypatch.setattr(
        react,
        "run_tool",
        lambda tool, value, timeout: seen.append(timeout) or "ok",
    )
    model = ScriptedModel([
        "Thought: search\nAction: web_search\nAction Input: python",
        f"{FINAL_TOKEN} done",
    ])
    loop = ReActLoop(model, {"web_search": lambda value: "results"}, "system", max_steps=2)
    assert loop.run("q") == "done"
    assert seen == [7.5]


def test_observation_prefix_is_not_doubled():
    model = ScriptedModel([
        "Thought: compute\nAction: calculator\nAction Input: 2+2",
        "Thought: compute again\nAction: calculator\nAction Input: 2+2",
        f"{FINAL_TOKEN} 4",
    ])
    events: list[str] = []
    loop = ReActLoop(model, {"calculator": lambda value: "4"}, "system", max_steps=3)
    assert loop.run("q", emit=events.append) == "4"

    all_messages = [
        message["content"] for turn in model.seen for message in turn
    ]
    assert all("Observation: Observation:" not in message for message in all_messages)
    assert all("Observation: Observation:" not in event for event in events)
    assert any("You already tried" in event for event in events)


def test_repeat_after_error_or_empty_result_is_allowed():
    calculator_calls: list[str] = []
    web_calls: list[str] = []

    def calculator(value: str) -> str:
        calculator_calls.append(value)
        return "Error: broken" if len(calculator_calls) == 1 else "4"

    def web(value: str) -> str:
        web_calls.append(value)
        return "web_search: No results found" if len(web_calls) == 1 else "results"

    model = ScriptedModel([
        "Thought: compute\nAction: calculator\nAction Input: 2+2",
        "Thought: retry\nAction: calculator\nAction Input: 2+2",
        "Thought: search\nAction: web_search\nAction Input: python",
        "Thought: retry\nAction: web_search\nAction Input: python",
        f"{FINAL_TOKEN} done",
    ])
    loop = ReActLoop(
        model,
        {"calculator": calculator, "web_search": web},
        "system",
        max_steps=5,
    )
    assert loop.run("q") == "done"
    assert calculator_calls == ["2+2", "2+2"]
    assert web_calls == ["python", "python"]
    assert loop.steps[0].observation.startswith("Error")
    assert loop.steps[1].observation == "4"
    assert "No results found" in loop.steps[2].observation
    assert loop.steps[3].observation == "results"


def test_final_answer_requires_unexecuted_file_read():
    question = "Read workspace/notes.txt and summarise it."
    model = ScriptedModel([
        f"{FINAL_TOKEN} The file could not be read.",
        "Thought: read now\nAction: local_file_reader\nAction Input: workspace/notes.txt",
        f"{FINAL_TOKEN} The file says Aurora is a research project.",
    ])
    events: list[str] = []
    calls: list[str] = []
    loop = ReActLoop(
        model,
        {"local_file_reader": lambda value: calls.append(value) or "Aurora is a research project."},
        "system",
        max_steps=3,
    )
    answer = loop.run(question, emit=events.append)

    assert calls == ["workspace/notes.txt"]
    assert answer == "The file says Aurora is a research project."
    assert sum("You have not completed" in event for event in events) == 1
    assert any(
        "You have not completed: read workspace/notes.txt. Do it, or explain why it is impossible."
        in event
        for event in events
    )


def test_final_answer_never_accepts_failure_claim_for_unexecuted_tool():
    model = ScriptedModel([
        f"{FINAL_TOKEN} The file could not be read.",
        f"{FINAL_TOKEN} The file could not be read.",
    ])
    events: list[str] = []
    loop = ReActLoop(model, {}, "system", max_steps=3)
    answer = loop.run("Read workspace/notes.txt and summarise it.", emit=events.append)

    assert answer.startswith("You have not completed: read workspace/notes.txt")
    assert "could not be read" not in answer
    assert sum("You have not completed" in event for event in events) == 1


def test_react_prompt_requires_evidence_for_search_and_file_claims():
    assert "Quote the exact version or facts found in search results" in REACT_SYSTEM_PROMPT
    assert 'Say "not found" only after a real web_search returned nothing useful' in REACT_SYSTEM_PROMPT
    assert "Only claim a file could not be read after local_file_reader was actually called" in REACT_SYSTEM_PROMPT

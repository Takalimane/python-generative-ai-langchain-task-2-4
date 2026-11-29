"""Framework-independent ReAct parser and loop used by console and Streamlit."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Callable, Mapping, Sequence

from .diagnostics import redact_secrets
from .tools import run_tool


FINAL_TOKEN = "Final Answer:"
NOT_FOUND_MESSAGE = "The uploaded documents don't contain enough information to answer that."
STOP_SEQUENCES = ["\nObservation:", "\nObservation"]
DEFAULT_TOOL_TIMEOUTS = {
    "calculator": 2.0,
    "local_file_reader": 5.0,
    "web_search": 20.0,
}

PARSE_RETRY_HINT = (
    "Observation: Invalid format. Use exactly one of:\n"
    "Thought: <brief reason>\nAction: <tool name>\nAction Input: <tool input>\n"
    "or: Final Answer: <answer>"
)

REPEAT_HINT = (
    "Observation: You already tried this exact tool call. "
    "Give the Final Answer now or try something different."
)

FINAL_NUDGE = (
    "Observation: The last tool result looks successful. "
    "If it answers the question, reply with Final Answer: <answer> now."
)


@dataclass(frozen=True)
class ReactStep:
    thought: str = ""
    action: str = ""
    action_input: str = ""
    final_answer: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


_OBSERVATION_LINE = re.compile(r"^\s*Observation\s*:", re.IGNORECASE)


def strip_model_invented_observations(text: str) -> str:
    """Discard anything from the first model-written Observation line onward."""
    lines = str(text).splitlines()
    for index, line in enumerate(lines):
        if _OBSERVATION_LINE.match(line):
            return "\n".join(lines[:index]).rstrip()
    return str(text).strip()


def _clean_value(value: str) -> str:
    """Clean a single-line field value."""
    result = value.strip()
    if result.startswith("```") and result.endswith("```"):
        result = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", result).strip()
    result = result.splitlines()[0].strip() if result else ""
    if len(result) >= 2 and result[0] == result[-1] and result[0] in "\"'`":
        result = result[1:-1].strip()
    result = result.lstrip("`").rstrip("`").strip()
    return result.rstrip("=").strip()


def parse_react_step(text: str) -> ReactStep:
    """Parse one ReAct step, ignoring model-invented observations and extra lines."""
    cleaned = strip_model_invented_observations(text)
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    if not cleaned:
        return ReactStep()
    if cleaned.startswith(FINAL_TOKEN):
        answer = cleaned[len(FINAL_TOKEN):].strip()
        return ReactStep(final_answer=answer) if answer else ReactStep()

    lines = [line.strip() for line in cleaned.splitlines()]
    thought = ""
    action = ""
    action_input = ""
    final_answer = None
    for line in lines:
        if line.startswith("Thought:") and not thought:
            thought = _clean_value(line[len("Thought:"):])
        elif line.startswith("Action Input:") and not action_input:
            action_input = _clean_value(line[len("Action Input:"):])
        elif line.startswith("Action:") and not action:
            action = _clean_value(line[len("Action:"):])
        elif line.startswith(FINAL_TOKEN) and final_answer is None:
            final_answer = line[len(FINAL_TOKEN):].strip()

    if action:
        return ReactStep(thought=thought, action=action, action_input=action_input)
    if final_answer:
        return ReactStep(final_answer=final_answer)
    return ReactStep()


@dataclass
class StepRecord:
    thought: str
    action: str
    action_input: str
    observation: str
    state: str = "done"


class ReActLoop:
    """Runs a text ReAct loop with bounded steps, stop sequences and redacted observations."""

    def __init__(
        self,
        model,
        tools: Mapping[str, Callable[[str], str]],
        system_prompt: str,
        max_steps: int = 8,
        tool_timeout: float = 5.0,
        observation_chars: int = 400,
        tool_timeouts: Mapping[str, float] | None = None,
        today: str | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.tool_timeout = tool_timeout
        self.observation_chars = observation_chars
        self.tool_timeouts = dict(DEFAULT_TOOL_TIMEOUTS)
        if tool_timeouts:
            self.tool_timeouts.update(tool_timeouts)
        self.steps: list[StepRecord] = []
        self.today = today or date.today().isoformat()

    def _timeout_for(self, tool: str) -> float:
        aliases = {"web_search": "TOOL_TIMEOUT_WEB"}
        env_name = aliases.get(tool, "TOOL_TIMEOUT_" + re.sub(r"[^A-Z0-9]+", "_", tool.upper()))
        raw = os.getenv(env_name)
        if raw:
            try:
                return max(0.05, float(raw))
            except ValueError:
                pass
        return self.tool_timeouts.get(tool, self.tool_timeout)

    def _call_model(self, messages: Sequence[dict]) -> str:
        invoke = getattr(self.model, "invoke", None)
        if invoke is None:
            raise RuntimeError("Model does not support invoke()")
        try:
            response = invoke(list(messages), stop=list(STOP_SEQUENCES))
        except TypeError:
            response = invoke(list(messages))
        content = getattr(response, "content", response)
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content)

    def _partial_answer(self) -> str:
        useful = [
            step.observation
            for step in self.steps
            if step.observation
            and not step.observation.startswith(("Error", "Tool error", "Unknown tool", "Observation:"))
        ]
        seen: list[str] = []
        for item in useful:
            if item not in seen:
                seen.append(item)
        if not seen:
            return "I reached the step limit without a usable result. Try a more specific question."
        joined = " ".join(seen)
        if len(joined) > 600:
            joined = joined[:600].rstrip() + "... [truncated]"
        return f"Step limit reached. Partial answer from the steps completed so far: {joined}"

    def run(self, question: str, emit: Callable[[str], None] | None = None) -> str:
        def say(text: str) -> None:
            if emit is not None:
                emit(text)

        safe_question = redact_secrets(str(question))
        dated_prompt = (
            f"{self.system_prompt}\n"
            f"Current date (system clock): {self.today}. Use this year for searches."
        )
        messages: list[dict] = [
            {"role": "system", "content": dated_prompt},
            {"role": "user", "content": f"Question: {safe_question}"},
        ]
        parse_errors = 0
        attempts: dict[tuple[str, str], int] = {}

        for _step_number in range(1, self.max_steps + 1):
            raw = self._call_model(messages)
            cleaned = strip_model_invented_observations(raw)
            parsed = parse_react_step(cleaned)
            if parsed.final_answer is not None:
                return parsed.final_answer

            if not parsed.action:
                parse_errors += 1
                if parse_errors >= 2:
                    say(PARSE_RETRY_HINT)
                    return "The model could not produce a valid action or final answer. Please try again."
                messages.append({"role": "assistant", "content": cleaned or "(empty)"})
                messages.append({"role": "user", "content": PARSE_RETRY_HINT})
                say(PARSE_RETRY_HINT)
                continue

            parse_errors = 0
            key = (parsed.action, parsed.action_input)
            attempts[key] = attempts.get(key, 0) + 1

            if attempts[key] >= 2:
                observation = REPEAT_HINT
            else:
                tool = self.tools.get(parsed.action)
                if tool is None:
                    observation = (
                        f"Unknown tool: {parsed.action}. Available tools: {', '.join(sorted(self.tools))}"
                    )
                else:
                    try:
                        observation = run_tool(
                            tool,
                            parsed.action_input,
                            timeout=self._timeout_for(parsed.action),
                        )
                    except Exception as exc:
                        observation = f"Tool error: {type(exc).__name__}"

            observation = redact_secrets(observation)
            if len(observation) > self.observation_chars:
                observation = observation[: self.observation_chars].rstrip() + "... [truncated]"

            record = StepRecord(
                thought=parsed.thought,
                action=parsed.action,
                action_input=parsed.action_input,
                observation=observation,
            )
            self.steps.append(record)
            messages.append({"role": "assistant", "content": cleaned})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

            successful = not observation.startswith(
                ("Error", "Tool error", "Unknown tool", "Observation:")
            )
            if successful and attempts[key] == 1:
                messages.append({"role": "system", "content": FINAL_NUDGE})

            say(f"Thought: {parsed.thought}" if parsed.thought else "Thought: (not provided)")
            say(f"Action: {parsed.action}")
            say(f"Action Input: {parsed.action_input}")
            say(f"Observation: {observation}")

        say(f"Step limit ({self.max_steps}) reached; using the best partial answer.")
        return self._partial_answer()

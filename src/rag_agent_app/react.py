"""Framework-independent ReAct parser and loop used by console and Streamlit."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Callable, Mapping, Sequence

from .diagnostics import (
    ProviderDailyLimitError,
    is_openrouter_free_daily_limit,
    openrouter_daily_limit_hint,
    redact_secrets,
)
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
FAILURE_CLAIMS = {
    "local_file_reader": (
        "could not be read",
        "couldn't be read",
        "cannot be read",
        "failed to read",
        "unable to read",
        "not readable",
    ),
    "web_search": (
        "not found",
        "no results",
        "could not find",
        "couldn't find",
    ),
}
ERROR_PREFIXES = ("Error", "Tool error", "Unknown tool", "Observation:")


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
_LEAKED_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9_.:-]*\s*/?>", re.IGNORECASE)
_LATE_FIELD = re.compile(r"\b(?:Thought|Action Input|Action|Final Answer)\s*:", re.IGNORECASE)


def strip_leaked_markup(text: str) -> str:
    """Turn model-leaked XML-like tokens into field boundaries."""
    return _LEAKED_TAG.sub("\n", str(text))


def strip_model_invented_observations(text: str) -> str:
    """Discard anything from the first model-written Observation line onward."""
    lines = strip_leaked_markup(text).splitlines()
    for index, line in enumerate(lines):
        if _OBSERVATION_LINE.match(line):
            return "\n".join(lines[:index]).rstrip()
    return strip_leaked_markup(text).strip()


_FILE_REFERENCE = re.compile(r"\b(?:read|open)\s+(?:the\s+)?[`\"']?([^\s,;]+)", re.IGNORECASE)
_SEARCH_HINT = re.compile(r"\b(search|look up|latest|current)\b", re.IGNORECASE)
_CALC_HINT = re.compile(r"\b(calculate|compute|how many days)\b", re.IGNORECASE)


def _as_observation(text: str) -> str:
    value = str(text).strip()
    if _OBSERVATION_LINE.match(value):
        return value
    return f"Observation: {value}"


def _has_real_content(observation: str) -> bool:
    value = str(observation).strip()
    if not value or value.startswith(ERROR_PREFIXES):
        return False
    lowered = value.lower().removeprefix("observation:").strip()
    return bool(lowered) and "no results found" not in lowered and not lowered.endswith("no results")


def _required_steps(question: str) -> list[tuple[str, str]]:
    steps: list[tuple[str, str]] = []
    for match in _FILE_REFERENCE.finditer(question):
        target = match.group(1).strip("\"'`.,;:!?")
        if target.lower().startswith("workspace/") or target.lower().endswith(
            (".txt", ".md", ".pdf", ".csv")
        ):
            steps.append(("local_file_reader", f"read {target}"))
    if _SEARCH_HINT.search(question):
        steps.append(("web_search", "web search"))
    if _CALC_HINT.search(question):
        steps.append(("calculator", "calculation"))
    unique: list[tuple[str, str]] = []
    for step in steps:
        if step not in unique:
            unique.append(step)
    return unique


def _has_unsupported_failure_claim(
    answer: str, missing_steps: list[tuple[str, str]]
) -> bool:
    lowered = answer.lower()
    for tool, _label in missing_steps:
        if any(phrase in lowered for phrase in FAILURE_CLAIMS.get(tool, ())):
            return True
    return False


def _clean_value(value: str) -> str:
    """Clean a single-line field value, cutting leaked tags and next fields."""
    result = str(value).strip()
    result = _LEAKED_TAG.sub("\n", result)
    result = _LATE_FIELD.split(result, maxsplit=1)[0].strip()
    if result.startswith("```") and result.endswith("```"):
        result = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", result).strip()
    result = result.splitlines()[0].strip() if result else ""
    if len(result) >= 2 and result[0] == result[-1] and result[0] in "\"'`":
        result = result[1:-1].strip()
    result = result.lstrip("`").rstrip("`").strip()
    return result.rstrip("=").strip()


def parse_react_step(text: str) -> ReactStep:
    """Parse one ReAct step, ignoring model-invented observations and extra lines."""
    cleaned = strip_model_invented_observations(strip_leaked_markup(text))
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
        count_request: Callable[[], None] | None = None,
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
        self.count_request = count_request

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
        attempted = False
        try:
            try:
                attempted = True
                response = invoke(list(messages), stop=list(STOP_SEQUENCES))
            except TypeError:
                attempted = False
                response = invoke(list(messages))
            if self.count_request is not None:
                self.count_request()
        except Exception as exc:
            if attempted or is_openrouter_free_daily_limit(exc):
                if self.count_request is not None:
                    self.count_request()
            if is_openrouter_free_daily_limit(exc):
                raise ProviderDailyLimitError(openrouter_daily_limit_hint(exc)) from exc
            raise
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
            if _has_real_content(step.observation)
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
        successful_keys: set[tuple[str, str]] = set()
        final_nudges: set[str] = set()
        required_steps = _required_steps(safe_question)

        for _step_number in range(1, self.max_steps + 1):
            raw = self._call_model(messages)
            cleaned = strip_model_invented_observations(raw)
            parsed = parse_react_step(cleaned)
            if parsed.final_answer is not None:
                executed = {step.action for step in self.steps}
                missing = [
                    (tool, label)
                    for tool, label in required_steps
                    if tool not in executed
                ]
                if missing:
                    tool, label = missing[0]
                    if label not in final_nudges:
                        final_nudges.add(label)
                        hint = (
                            f"Observation: You have not completed: {label}. "
                            "Do it, or explain why it is impossible."
                        )
                        messages.append({"role": "assistant", "content": cleaned})
                        messages.append({"role": "user", "content": hint})
                        say(hint)
                        continue
                    if _has_unsupported_failure_claim(parsed.final_answer, missing):
                        return (
                            f"You have not completed: {label}. "
                            "Do it, or explain why it is impossible."
                        )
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
            previous_attempts = attempts.get(key, 0)
            attempts[key] = previous_attempts + 1

            if previous_attempts and key in successful_keys:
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
            observation_message = _as_observation(observation)
            messages.append({"role": "assistant", "content": cleaned})
            messages.append({"role": "user", "content": observation_message})

            successful = _has_real_content(observation)
            if successful:
                successful_keys.add(key)
                if attempts[key] == 1:
                    messages.append({"role": "system", "content": FINAL_NUDGE})
            else:
                successful_keys.discard(key)

            say(f"Thought: {parsed.thought}" if parsed.thought else "Thought: (not provided)")
            say(f"Action: {parsed.action}")
            say(f"Action Input: {parsed.action_input}")
            say(observation_message)

        say(f"Step limit ({self.max_steps}) reached; using the best partial answer.")
        return self._partial_answer()

"""Framework-independent ReAct parser and loop used by console and Streamlit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .diagnostics import redact_secrets
from .tools import run_tool


FINAL_TOKEN = "Final Answer:"
NOT_FOUND_MESSAGE = "The uploaded documents don't contain enough information to answer that."

PARSE_RETRY_HINT = (
    "Observation: Invalid format. Use exactly one of:\n"
    "Thought: <brief reason>\nAction: <tool name>\nAction Input: <tool input>\n"
    "or: Final Answer: <answer>"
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


def parse_react_step(text: str) -> ReactStep:
    """Parse one ReAct step. Malformed steps become a retry-hint step."""
    cleaned = str(text).strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    if not cleaned:
        return ReactStep(final_answer="")
    if cleaned.startswith(FINAL_TOKEN):
        answer = cleaned[len(FINAL_TOKEN):].strip()
        if not answer:
            return ReactStep()
        return ReactStep(final_answer=answer)

    thought_match = re.search(r"^\s*Thought:\s*(.*?)(?=^\s*(?:Action:|Action Input:|Final Answer:)|\Z)", cleaned, re.M | re.S)
    action_match = re.search(r"^\s*Action:\s*(.*?)(?=^\s*Action Input:|^\s*Thought:|^\s*Final Answer:|\Z)", cleaned, re.M | re.S)
    input_match = re.search(r"^\s*Action Input:\s*(.*?)(?=^\s*Thought:|^\s*Action:|^\s*Final Answer:|\Z)", cleaned, re.M | re.S)

    if cleaned.startswith("Final Answer:"):
        return ReactStep(final_answer=cleaned[len("Final Answer:"):].strip())

    if not (thought_match and action_match and input_match):
        if action_match and input_match:
            action = action_match.group(1).strip()
            action_input = input_match.group(1).strip().strip('"').strip("'")
            if action:
                return ReactStep(
                    thought=(thought_match.group(1).strip() if thought_match else ""),
                    action=action,
                    action_input=action_input,
                )
        return ReactStep()

    thought = thought_match.group(1).strip()
    action = action_match.group(1).strip()
    action_input = input_match.group(1).strip()
    if action_input.startswith("```"):
        action_input = re.sub(r"^```[a-z]*\s*|\s*```$", "", action_input).strip()
    if len(action_input) >= 2 and action_input[0] == action_input[-1] and action_input[0] in "\"'":
        action_input = action_input[1:-1].strip()
    if not action:
        return ReactStep()
    return ReactStep(thought=thought, action=action, action_input=action_input)


@dataclass
class StepRecord:
    thought: str
    action: str
    action_input: str
    observation: str
    state: str = "done"


class ReActLoop:
    """Runs a text ReAct loop with bounded steps and redacted observations."""

    def __init__(
        self,
        model,
        tools: Mapping[str, Callable[[str], str]],
        system_prompt: str,
        max_steps: int = 6,
        tool_timeout: float = 5.0,
        observation_chars: int = 400,
    ) -> None:
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.tool_timeout = tool_timeout
        self.observation_chars = observation_chars
        self.steps: list[StepRecord] = []

    def _call_model(self, messages: Sequence[dict]) -> str:
        invoke = getattr(self.model, "invoke", None)
        if invoke is None:
            raise RuntimeError("Model does not support invoke()")
        response = invoke(list(messages))
        content = getattr(response, "content", response)
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content)

    def run(self, question: str, emit: Callable[[str], None] | None = None) -> str:
        def say(text: str) -> None:
            if emit is not None:
                emit(text)

        safe_question = redact_secrets(str(question))
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Question: {safe_question}"},
        ]
        parse_errors = 0
        for step_number in range(1, self.max_steps + 1):
            raw = self._call_model(messages)
            parsed = parse_react_step(raw)
            if parsed.final_answer is not None:
                return parsed.final_answer

            if not parsed.action:
                parse_errors += 1
                if parse_errors >= 2:
                    say(PARSE_RETRY_HINT)
                    return "The model could not produce a valid action or final answer. Please try again."
                messages.append({"role": "assistant", "content": raw or "(empty)"})
                messages.append({"role": "user", "content": PARSE_RETRY_HINT})
                say(PARSE_RETRY_HINT)
                continue

            parse_errors = 0
            tool = self.tools.get(parsed.action)
            if tool is None:
                observation = f"Unknown tool: {parsed.action}. Available tools: {', '.join(sorted(self.tools))}"
            else:
                try:
                    observation = run_tool(tool, parsed.action_input, timeout=self.tool_timeout)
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
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Observation: {observation}"})
            say(f"Thought: {parsed.thought}" if parsed.thought else "Thought: (not provided)")
            say(f"Action: {parsed.action}")
            say(f"Action Input: {parsed.action_input}")
            say(f"Observation: {observation}")

        say(f"Step limit ({self.max_steps}) reached without a final answer.")
        return (
            "I reached the step limit before finding a final answer. "
            "Try a more specific question."
        )

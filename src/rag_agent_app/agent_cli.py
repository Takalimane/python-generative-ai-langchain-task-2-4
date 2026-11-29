"""Console entry point for the Task 3 tool-using agent."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .agent import build_agent, build_react_loop
from .config import AppConfig
from .diagnostics import (
    ConfigError,
    configure_console_utf8,
    friendly_error,
    install_redacting_logs,
    redact_secrets,
    sanitize_key,
)
from .providers import build_chat_model


COLORS = {
    "thought": "\033[36m",
    "action": "\033[35m",
    "input": "\033[33m",
    "observation": "\033[32m",
    "final": "\033[1;32m",
    "error": "\033[31m",
    "dim": "\033[2m",
    "reset": "\033[0m",
}


class Printer:
    def __init__(self, use_color: bool) -> None:
        self.use_color = use_color and sys.stdout.isatty()

    def line(self, kind: str, text: str) -> None:
        color = COLORS.get(kind, "") if self.use_color else ""
        reset = COLORS["reset"] if self.use_color else ""
        print(f"{color}{text}{reset}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_agent_app.agent_cli",
        description="Console tool agent with ReAct or native tool-calling mode.",
    )
    parser.add_argument("--ask", metavar="QUESTION", help="answer one question and exit")
    parser.add_argument(
        "--provider",
        choices=["gemini", "openrouter", "openai"],
        help="chat provider (default: key-aware Gemini/OpenRouter/OpenAI)",
    )
    parser.add_argument("--model", help="chat model name")
    parser.add_argument("--max-steps", type=int, default=8, help="maximum ReAct steps (default: 8)")
    parser.add_argument("--mode", choices=["react", "tools"], default="react", help="agent mode (default: react)")
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colours")
    parser.add_argument("--save", metavar="PATH", help="write the redacted run to a UTF-8 Markdown file")
    return parser


def _config(args: argparse.Namespace) -> AppConfig:
    config = AppConfig.from_env()
    if args.provider:
        config = replace(config, provider=args.provider)
    if args.model:
        config = replace(config, chat_model=args.model)
    if args.provider == "gemini" or (not args.provider and config.provider == "gemini"):
        config = replace(config, embedding_provider="gemini")
    return config


def _model(config: AppConfig):
    if config.provider == "gemini":
        key = sanitize_key(config.gemini_key or "")
        if not key:
            raise ConfigError("GEMINI_API_KEY is required for the Gemini provider")
        config = replace(config, gemini_key=key)
    return build_chat_model(config)


def save_run(path: str, question: str, config: AppConfig, transcript: list[str], answer: str) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# Agent run",
        "",
        f"- Timestamp: {timestamp}",
        f"- Provider: {config.provider}",
        f"- Model: {config.chat_model}",
        "",
        "## Question",
        "",
        redact_secrets(question),
        "",
        "## Transcript",
        "",
    ]
    lines.extend(redact_secrets(item) for item in transcript)
    lines.extend(["", "## Final Answer", "", redact_secrets(answer)])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def answer_question(args: argparse.Namespace, question: str, printer: Printer) -> str:
    if args.max_steps < 1:
        raise ConfigError("--max-steps must be at least 1")
    config = _config(args)
    model = _model(config)
    transcript: list[str] = []

    def emit_line(kind: str, text: str) -> None:
        safe = redact_secrets(text)
        transcript.append(safe)
        printer.line(kind, safe)

    if args.mode == "tools":
        from langchain_core.callbacks import BaseCallbackHandler

        class ToolPrinter(BaseCallbackHandler):
            def on_tool_start(self, serialized, input_str, **kwargs) -> None:
                name = serialized.get("name", "tool")
                emit_line("action", f"Action: {name}")
                emit_line("input", f"Action Input: {input_str}")

            def on_tool_end(self, output, **kwargs) -> None:
                text = str(output)
                if len(text) > 400:
                    text = text[:400].rstrip() + "... [truncated]"
                emit_line("observation", f"Observation: {text}")

            def on_tool_error(self, error, **kwargs) -> None:
                emit_line("error", f"Observation: Tool error: {type(error).__name__}")

        from langchain_core.tools import StructuredTool

        from .tools import web_search

        plain_web = StructuredTool.from_function(
            func=lambda query: web_search(query, tavily_key=config.tavily_key),
            name="web_search",
            description="Search the live web for current information.",
        )
        executor = build_agent(model, web_search=plain_web, include_web=True)
        emit_line("thought", "Thought: Running native tool-calling agent")
        try:
            result = executor.invoke(
                {"input": question, "chat_history": []},
                config={"callbacks": [ToolPrinter()]},
            )
            answer = str(result.get("output", "")) if isinstance(result, dict) else str(result)
        except Exception as exc:
            title, hint, _auth = friendly_error(exc)
            emit_line("error", f"Error: {title}. {hint}")
            if args.save:
                save_run(args.save, question, config, transcript, "")
            return ""
        emit_line("final", f"Final Answer: {answer}")
        if args.save:
            save_run(args.save, question, config, transcript, answer)
        return answer

    loop = build_react_loop(
        model,
        tavily_key=config.tavily_key,
        max_steps=args.max_steps,
        tool_timeout=2.0,
    )

    def emit(text: str) -> None:
        if text.startswith("Thought:"):
            emit_line("thought", text)
        elif text.startswith("Action Input:"):
            emit_line("input", text)
        elif text.startswith("Action:"):
            emit_line("action", text)
        elif text.startswith("Observation:"):
            emit_line("observation", text)
        elif "Invalid format" in text or "Step limit" in text:
            emit_line("error", text)
        else:
            emit_line("dim", text)

    try:
        answer = loop.run(question, emit=emit)
    except Exception as exc:
        title, hint, _auth = friendly_error(exc)
        emit_line("error", f"{title}. {hint}")
        if args.save:
            save_run(args.save, question, config, transcript, "")
        return ""
    emit_line("final", f"Final Answer: {answer}")
    if args.save:
        save_run(args.save, question, config, transcript, answer)
    return answer


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    load_dotenv()
    install_redacting_logs()
    args = build_parser().parse_args(argv)
    printer = Printer(use_color=not args.no_color)

    try:
        if args.ask:
            answer_question(args, args.ask, printer)
            return 0
        printer.line("dim", "Knowledge Studio agent. Type 'exit' or press Ctrl-C to quit.")
        while True:
            try:
                question = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                printer.line("dim", "Goodbye.")
                return 0
            if question.lower() in {"exit", "quit", "q"}:
                printer.line("dim", "Goodbye.")
                return 0
            if not question:
                continue
            try:
                answer_question(args, question, printer)
            except ConfigError as exc:
                printer.line("error", f"Configuration error: {exc}")
            except Exception as exc:
                title, hint, _auth = friendly_error(exc)
                printer.line("error", f"{title}. {hint}")
    except ConfigError as exc:
        printer.line("error", f"Configuration error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

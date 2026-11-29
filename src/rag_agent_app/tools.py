"""Safe tools shared by the console agent and the Streamlit UI."""

from __future__ import annotations

import ast
import math
import operator
import queue
import threading
from pathlib import Path
from typing import Callable

from langchain_core.tools import StructuredTool

from .diagnostics import redact_secrets


ALLOWED_ROOT = (Path.cwd() / "workspace").resolve()
ALLOWED_ROOT.mkdir(parents=True, exist_ok=True)


def calculate(expression: str) -> str:
    if len(expression) > 200:
        return "Calculator error: expression is too long"

    functions = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "floor": math.floor,
        "ceil": math.ceil,
        "abs": abs,
        "round": round,
    }
    constants = {"pi": math.pi, "e": math.e}

    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.FloorDiv: operator.floordiv,
    }

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            if isinstance(node.op, ast.Pow):
                right = evaluate(node.right)
                if not isinstance(right, (int, float)) or abs(float(right)) > 1000:
                    raise ValueError("Exponent is too large")
                base = evaluate(node.left)
                if isinstance(base, (int, float)) and abs(float(base)) > 1000 and abs(float(right)) > 100:
                    raise ValueError("Exponent is too large")
            return operators[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in functions or node.keywords:
                raise ValueError("Function is not allowed")
            arguments = [evaluate(argument) for argument in node.args]
            if len(arguments) > 3:
                raise ValueError("Too many function arguments")
            return functions[node.func.id](*arguments)
        if isinstance(node, ast.Name) and node.id in constants:
            return constants[node.id]
        raise ValueError("Only arithmetic operations are allowed")

    try:
        return str(evaluate(ast.parse(expression, mode="eval").body))
    except (SyntaxError, ZeroDivisionError, ValueError, TypeError, OverflowError) as exc:
        return f"Calculator error: {exc}"


def read_local_file(path: str) -> str:
    relative = Path(path)
    if relative.is_absolute():
        return "Error: file access is restricted to the project workspace"
    denied_names = {".git", ".streamlit"}
    if relative.parts and (relative.parts[0] in denied_names):
        return "Error: file access is restricted to the project workspace"
    if any(part.startswith(".env") for part in relative.parts):
        return "Error: file access is restricted to the project workspace"
    if relative.name.startswith(".") and relative.name not in {".gitignore"}:
        return "Error: file access is restricted to the project workspace"

    candidate = (ALLOWED_ROOT / relative).resolve(strict=False)
    if not candidate.is_relative_to(ALLOWED_ROOT):
        return "Error: file access is restricted to the project workspace"
    if candidate.is_symlink():
        return "Error: symbolic links are not allowed"
    if not candidate.is_file():
        return f"Error: file not found: {path}"
    if candidate.stat().st_size > 200_000:
        return "Error: file exceeds the 200 KB reading limit"
    try:
        return redact_secrets(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        return f"Error: could not read file: {exc}"


def web_search(query: str, tavily_key: str | None = None, max_results: int = 5) -> str:
    """Search the live web. Uses Tavily when a key is supplied, else DuckDuckGo."""
    try:
        if tavily_key:
            from langchain_community.tools.tavily_search import TavilySearchResults

            search = TavilySearchResults(max_results=max_results, tavily_api_key=tavily_key)
        else:
            from langchain_community.tools import DuckDuckGoSearchRun

            search = DuckDuckGoSearchRun()
        return redact_secrets(str(search.invoke(query)))
    except Exception as exc:
        return f"Web search error: {type(exc).__name__}"


def run_tool(tool: Callable[[str], str], argument: str, timeout: float = 5.0) -> str:
    """Call a tool with a wall-clock timeout (thread-based, Windows-safe)."""
    result: queue.Queue[str] = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            result.put(str(tool(argument)))
        except Exception as exc:
            result.put(f"Tool error: {type(exc).__name__}: {exc}")

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=max(0.05, float(timeout)))
    if thread.is_alive():
        return f"Tool error: timed out after {timeout:g}s"
    try:
        return result.get_nowait()
    except queue.Empty:
        return "Tool error: no result"


def build_core_tools(tavily_key: str | None = None) -> list[StructuredTool]:
    return [
        StructuredTool.from_function(
            func=calculate,
            name="calculator",
            description="Calculate a mathematical expression safely. Input: one arithmetic expression.",
        ),
        StructuredTool.from_function(
            func=read_local_file,
            name="local_file_reader",
            description="Read a UTF-8 text file inside the project workspace. Input: relative file path.",
        ),
        StructuredTool.from_function(
            func=lambda query: web_search(query, tavily_key=tavily_key),
            name="web_search",
            description="Search the live web for current information. Input: a search query.",
        ),
    ]


TOOL_FUNCTIONS = {
    "calculator": calculate,
    "local_file_reader": read_local_file,
    "web_search": web_search,
}

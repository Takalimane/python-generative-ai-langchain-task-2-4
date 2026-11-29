"""Safe tools shared by the console agent and the Streamlit UI."""

from __future__ import annotations

import ast
import math
import operator
import queue
import re
import threading
import time
from pathlib import Path
from typing import Callable

from langchain_core.tools import StructuredTool

from .diagnostics import redact_secrets


ALLOWED_ROOT = (Path.cwd() / "workspace").resolve()
ALLOWED_ROOT.mkdir(parents=True, exist_ok=True)


def calculate(expression: str) -> str:
    expression = str(expression).strip().strip('"').strip("'").strip("`").strip()
    expression = expression.rstrip("=").strip()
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


RESTRICTED = "Error: file access is restricted to the project workspace"
SENSITIVE_NAMES = {"id_rsa", "secrets.toml"}
SENSITIVE_SUFFIXES = {".key", ".pem", ".p12", ".pfx", ".secret"}


def _normalize_workspace_path(raw: str) -> str | None:
    value = str(raw).strip().strip('"').strip("'").replace("\\", "/")
    if re.match(r"^[A-Za-z]:", value) or value.startswith("//"):
        return None
    while value.startswith("/") or value.startswith("./"):
        value = value[1:] if value.startswith("/") else value[2:]
    if value.startswith("workspace/"):
        value = value[len("workspace/"):]
    elif value == "workspace":
        value = ""
    return value


def _available_files(limit: int = 50) -> list[str]:
    root = ALLOWED_ROOT.resolve(strict=False)
    if not root.is_dir():
        return []
    files: list[str] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        name = path.name.lower()
        if name in SENSITIVE_NAMES or Path(name).suffix in SENSITIVE_SUFFIXES:
            continue
        files.append(relative.as_posix())
    return sorted(files)[:limit]


def read_local_file(path: str) -> str:
    relative_value = _normalize_workspace_path(path)
    if relative_value is None:
        return RESTRICTED

    relative = Path(relative_value)
    parts = relative.parts
    if ".." in parts:
        return RESTRICTED
    if any(part.startswith(".env") for part in parts):
        return RESTRICTED
    if any(
        part.startswith(".") and part not in {".gitignore"}
        for part in parts
    ):
        return RESTRICTED
    name = relative.name.lower()
    if name in SENSITIVE_NAMES or Path(name).suffix in SENSITIVE_SUFFIXES:
        return RESTRICTED

    raw_candidate = ALLOWED_ROOT / relative
    if raw_candidate.is_symlink():
        return "Error: symbolic links are not allowed"
    candidate = raw_candidate.resolve(strict=False)
    if not candidate.is_relative_to(ALLOWED_ROOT.resolve(strict=False)):
        return RESTRICTED
    if not candidate.is_file():
        available = _available_files()
        listing = ", ".join(available) if available else "no files are available"
        return f"Error: file not found: {path}. Available files: {listing}"
    if candidate.stat().st_size > 200_000:
        return "Error: file exceeds the 200 KB reading limit"
    try:
        return redact_secrets(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        return f"Error: could not read file: {exc}"


def _ddgs_text(query: str, timeout: float, max_results: int) -> list[dict]:
    from ddgs import DDGS

    with DDGS(timeout=timeout) as client:
        return client.text(query, max_results=max_results)


def _is_transient_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return bool(re.search(r"timeout|timed out|connect|rate|temporar|429|502|503|504", text))


def _retry_web_search(operation: Callable[[], str], sleep: Callable[[float], None]) -> str:
    for attempt in range(2):
        try:
            return operation()
        except Exception as exc:
            if attempt == 0 and _is_transient_error(exc):
                sleep(1.0)
                continue
            raise
    return ""


def _compact_text(value, limit: int = 240) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) > limit:
        return text[:limit].rstrip() + "..."
    return text


def _first_value(item: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if value not in (None, "", [], {}):
            return str(value)
    return ""


def _is_result_dict(item: dict) -> bool:
    return any(
        key in item
        for key in ("title", "name", "url", "href", "link", "content", "body", "snippet", "description")
    )


def _format_result_item(item, position: int) -> str:
    if isinstance(item, dict):
        title = _compact_text(_first_value(item, ("title", "name")), 160)
        url = _compact_text(_first_value(item, ("url", "href", "link")), 200)
        snippet = _compact_text(
            _first_value(item, ("content", "body", "snippet", "description"))
        )
        label = title or url or "Result"
        line = f"{position}. {label}"
        if url and url != label:
            line += f" ({url})"
        return f"{line}: {snippet}" if snippet else line
    text = _compact_text(item)
    return f"{position}. {text}" if text else ""


def _format_search_results(payload, backend: str) -> str:
    answer = ""
    items = payload
    if isinstance(payload, dict):
        answer = _compact_text(payload.get("answer"), 300)
        items = payload.get("results")
        if not items:
            items = payload.get("data") or payload.get("items")
        if not items and not answer and _is_result_dict(payload):
            items = [payload]
    elif isinstance(payload, str):
        items = [payload] if payload.strip() else []

    parts: list[str] = []
    if answer:
        parts.append(f"Answer: {answer}")
    for position, item in enumerate(list(items or [])[:5], start=1):
        line = _format_result_item(item, position)
        if line:
            parts.append(line)
    if not parts:
        return f"{backend}: No results found"
    return f"{backend}: " + " ".join(parts)


def web_search(
    query: str,
    tavily_key: str | None = None,
    max_results: int = 5,
    timeout: float = 20.0,
    sleep: Callable[[float], None] | None = None,
) -> str:
    """Search the live web. Uses Tavily when a key is supplied, else ddgs."""
    backend = "tavily" if tavily_key else "ddgs"

    def operation() -> str:
        if tavily_key:
            from langchain_tavily import TavilySearch

            search = TavilySearch(max_results=max_results, tavily_api_key=tavily_key)
            return _format_search_results(search.invoke(query), backend)
        return _format_search_results(_ddgs_text(query, timeout, max_results), backend)

    try:
        return redact_secrets(_retry_web_search(operation, sleep or time.sleep))
    except Exception as exc:
        reason = "transient failure" if _is_transient_error(exc) else type(exc).__name__
        return f"Web search error ({backend}): {reason}"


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
            description=(
                "Read a UTF-8 text file inside the project workspace. "
                "Input: one relative path, optionally prefixed with workspace/ or a leading slash."
            ),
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

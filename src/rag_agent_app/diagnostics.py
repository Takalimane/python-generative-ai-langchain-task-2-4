from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import httpx


class ConfigError(ValueError):
    pass


class StageError(RuntimeError):
    def __init__(self, stage: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.stage = stage
        self.hint = hint


class ProviderDailyLimitError(RuntimeError):
    def __init__(self, hint: str) -> None:
        super().__init__(hint)
        self.hint = hint
        self.status_code = 429


@dataclass(frozen=True)
class ProviderErrorInfo:
    stage: str
    provider: str
    model: str
    status: str
    hint: str
    auth: bool
    daily_limit: bool


DAILY_LIMIT_MESSAGE = (
    "OpenRouter free daily limit reached (50 requests/day without credits). "
    "Resets at {reset}. Options: wait for reset, or use another provider."
)
DAILY_LIMIT_MARKERS = (
    "openrouter_free_tier_daily",
    "free-models-per-day",
    "free models per day",
)


def _response_headers(exc: Exception) -> Any:
    response = getattr(exc, "response", None)
    for candidate in (response, getattr(exc, "headers", None), exc):
        headers = getattr(candidate, "headers", candidate)
        if hasattr(headers, "get") and hasattr(headers, "keys"):
            return headers
    return None


def _header_value(exc: Exception, name: str) -> str | None:
    headers = _response_headers(exc)
    if headers is None:
        return None
    for key in headers.keys():
        if str(key).lower() == name.lower():
            value = headers.get(key)
            return str(value) if value is not None else None
    return None


def provider_status_code(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status is None:
        match = re.search(r"\b([45]\d{2})\b", str(exc))
        status = match.group(1) if match else None
    return str(status) if status else "unknown"


def is_openrouter_free_daily_limit(exc: Exception) -> bool:
    if isinstance(exc, ProviderDailyLimitError):
        return True
    status = provider_status_code(exc)
    if status != "429" and "429" not in str(exc):
        return False
    text = str(exc).lower()
    return any(marker in text for marker in DAILY_LIMIT_MARKERS)


def openrouter_daily_limit_hint(exc: Exception) -> str:
    if isinstance(exc, ProviderDailyLimitError):
        return exc.hint
    raw_reset = _header_value(exc, "X-RateLimit-Reset")
    reset = "an unknown time"
    if raw_reset and raw_reset.isdigit():
        try:
            epoch = int(raw_reset)
            if epoch > 10_000_000_000:
                epoch /= 1000
            local = datetime.fromtimestamp(epoch).astimezone()
            reset = local.strftime("%Y-%m-%d %H:%M:%S %Z")
        except (OSError, OverflowError, ValueError):
            reset = "an unknown time"
    return DAILY_LIMIT_MESSAGE.format(reset=reset)


def provider_error_info(
    exc: Exception,
    stage: str,
    provider: str = "unknown",
    model: str = "unknown",
) -> ProviderErrorInfo:
    daily_limit = is_openrouter_free_daily_limit(exc)
    title, hint, auth = friendly_error(exc)
    if daily_limit:
        hint = openrouter_daily_limit_hint(exc)
    if getattr(exc, "hint", None):
        hint = redact_secrets(str(exc.hint))
    return ProviderErrorInfo(
        stage=stage,
        provider=provider or "unknown",
        model=model or "unknown",
        status=provider_status_code(exc),
        hint=f"{title}: {hint}" if not daily_limit else hint,
        auth=auth,
        daily_limit=daily_limit,
    )


def provider_error_summary(
    exc: Exception,
    stage: str,
    provider: str = "unknown",
    model: str = "unknown",
) -> str:
    info = provider_error_info(exc, stage, provider, model)
    return redact_secrets(
        f"{info.stage} error: {info.provider}/{info.model} · "
        f"status {info.status} · {info.hint}"
    )


def write_run_report(
    path: str | Path,
    title: str,
    config: Any,
    question: str,
    transcript: list[str],
    answer: str,
) -> Path:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    provider = getattr(config, "provider", "unknown")
    model = getattr(config, "chat_model", "unknown")
    lines = [
        f"# {title}",
        "",
        f"- Timestamp: {timestamp}",
        f"- Provider: {provider}",
        f"- Model: {model}",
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
    return target


def sanitize_key(raw: str | None) -> str:
    if raw is None:
        return ""
    value = raw.strip().strip('"').strip("'").strip()
    if value.lower().startswith("bearer "):
        value = value[7:].strip()
    value = value.strip('"').strip("'").strip()
    if any(character.isspace() for character in value):
        raise ConfigError("API key contains whitespace")
    return value


def describe_key(key: str | None) -> dict:
    value = sanitize_key(key)
    return {
        "present": bool(value),
        "length": len(value),
        "prefix_ok": value.startswith(("sk-or-", "AIza")),
        "has_whitespace": bool(key and any(character.isspace() for character in key)),
        "has_quotes": bool(key and ("\"" in key or "'" in key)),
        "has_bearer_prefix": bool(key and key.strip().lower().startswith("bearer ")),
        "looks_like_other_provider": bool(
            value
            and not value.startswith(("sk-or-", "AIza"))
            and (
                value.startswith("sk-")
                or value.startswith("AIza")
                or len(value) < 12
            )
        ),
    }


def _host(value: str | None) -> str | None:
    if not value:
        return None
    parsed = urlparse(value if "://" in value else f"//{value}")
    return parsed.hostname


def describe_env() -> dict:
    env_keys = (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    )
    result = {key.lower(): bool(os.getenv(key)) for key in env_keys}

    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        result[name.lower()] = _host(os.getenv(name))
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        result[name.lower()] = _host(os.getenv(name))
    return result


USER_ID_PATTERN = re.compile(
    r"(?i)\b(user[_-]?id|owner[_-]?id|org(?:anization)?[_-]?id|account[_-]?id|session[_-]?id|request[_-]?id)"
    r"\s*[:=]\s*[\"']?([^,\s;\"']+)[\"']?"
)
GENERIC_ID_PATTERN = re.compile(
    r"(?i)([\"']?[a-z][a-z0-9_-]*[_-]?id[\"']?\s*[:=]\s*)([\"'])([^\"']+)\2"
)
HEADER_PATTERN = re.compile(
    r"(?i)\b(authorization|api[-_]?key|x[-_]?api[-_]?key|cookie|set[-_]?cookie|http[-_]?referer|x[-_]?title)"
    r"(\s*[:=]\s*)[^\n,;]+"
)
METADATA_PATTERN = re.compile(r"(?i)\bmetadata\s*[:=]\s*(?:\{[^{}\n]*\}|\[[^\]\n]*\])")

SECRET_PATTERNS = (
    re.compile(r"sk-or-[A-Za-z0-9_-]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"Bearer\s+\S+", re.IGNORECASE),
)


def redact_secrets(text: str) -> str:
    result = str(text)
    result = HEADER_PATTERN.sub(lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]", result)
    result = METADATA_PATTERN.sub(lambda match: re.sub(r"[:=]\s*.*", "=[REDACTED]", match.group(0)), result)
    result = USER_ID_PATTERN.sub(lambda match: f"{match.group(1)}=[REDACTED]", result)
    result = GENERIC_ID_PATTERN.sub(lambda match: f"{match.group(1)}[REDACTED]", result)
    for pattern in SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_secrets(record.getMessage())
        record.args = ()
        return True


def configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def suppress_third_party_warnings() -> None:
    warnings.filterwarnings(
        "ignore",
        message=".*TavilySearchResults.*",
        category=DeprecationWarning,
    )
    warnings.filterwarnings(
        "ignore",
        category=DeprecationWarning,
        module=r"^(langchain_community|langchain_openai|langchain_google_genai|tavily|ddgs)(\.|$)",
    )


def install_redacting_logs() -> None:
    redactor = RedactingFilter()
    for logger_name in ("", "httpx", "openai", "httpcore"):
        logger = logging.getLogger(logger_name)
        if not any(isinstance(item, RedactingFilter) for item in logger.filters):
            logger.addFilter(redactor)
    suppress_third_party_warnings()


def preflight_openrouter(key: str, timeout: float = 10.0) -> tuple[int | None, str]:
    value = sanitize_key(key)
    if not value:
        return None, "Missing OpenRouter API key"
    try:
        response = httpx.get(
            "https://openrouter.ai/api/v1/key",
            headers={
                "Authorization": f"Bearer {value}",
                "HTTP-Referer": "https://github.com/Takalimane/python-generative-ai-langchain-task-2-4",
                "X-Title": "Knowledge Studio",
            },
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return None, f"Network error: {type(exc).__name__}"

    if response.status_code == 200:
        return 200, "Verified"
    if response.status_code == 401:
        return 401, "OpenRouter rejected the key"
    if response.status_code == 402:
        return 402, "Account or model needs credits"
    if response.status_code == 404:
        return 404, "Model endpoint unavailable"
    if response.status_code == 429:
        return 429, "OpenRouter rate limit reached"
    return response.status_code, "OpenRouter connection failed"


def friendly_error(exc: Exception) -> tuple[str, str, bool]:
    status = provider_status_code(exc)
    name = exc.__class__.__name__
    if is_openrouter_free_daily_limit(exc):
        return "Rate limit reached", openrouter_daily_limit_hint(exc), True
    if isinstance(exc, ConfigError) or name == "AuthenticationError" or status == "401":
        return "Authentication rejected", "Check the provider key and try again.", True
    if name == "RateLimitError" or status == "429":
        return "Rate limit reached", "Wait briefly, then retry.", True
    if status == "402":
        return "Credits or quota required", "Add provider credits or choose another model.", True
    if name == "NotFoundError" or status == "404":
        return "Model unavailable", "The selected model or endpoint was not found.", True
    if name in {"APIConnectionError", "APITimeoutError"}:
        return "Connection failed", "Check the network or proxy and retry.", True
    if name == "ResourceExhausted":
        return "Provider quota reached", "The free quota is temporarily exhausted.", True
    if name == "InvalidArgument":
        return "Request rejected", "Check the provider and model settings.", True
    return "Request could not be completed", "Review the settings and retry.", True

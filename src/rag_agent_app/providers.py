from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from .config import AppConfig
from .diagnostics import ConfigError, describe_key, redact_secrets, sanitize_key


LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LOCAL_EMBEDDING_SIZE_GB = 0.067
EMBEDDING_MODELS = {
    "gemini": "models/gemini-embedding-001",
    "openai": "text-embedding-3-small",
    "local": LOCAL_EMBEDDING_MODEL,
}
DEFAULT_DIMENSIONS = {"gemini": 3072, "openai": 1536, "local": 384}
_LOCAL_NOTICE_SHOWN = False
_FALLBACK_NOTICE_SHOWN = False
_PROBE_FAILURES: dict[tuple[str, tuple], str] = {}


@dataclass(frozen=True)
class EmbeddingSpec:
    backend: str
    model: str
    dimension: int

    def as_dict(self) -> dict:
        return {
            "backend": self.backend,
            "model": self.model,
            "dimension": self.dimension,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EmbeddingSpec":
        return cls(
            backend=str(data.get("backend", "")).lower(),
            model=str(data.get("model", "")),
            dimension=int(data.get("dimension", 0)),
        )


@dataclass(frozen=True)
class EmbeddingBundle:
    embeddings: Embeddings
    spec: EmbeddingSpec


def _print_notice(message: str) -> None:
    print(message, file=sys.stderr)


def _cache_directory() -> Path:
    configured = os.getenv("FASTEMBED_CACHE_PATH")
    return Path(configured) if configured else Path(tempfile.gettempdir()) / "fastembed_cache"


def _local_model_is_cached(model_name: str) -> bool:
    try:
        from fastembed import TextEmbedding
        from huggingface_hub.file_download import repo_folder_name

        description = next(
            model
            for model in TextEmbedding.list_supported_models()
            if model["model"].lower() == model_name.lower()
        )
        hf_source = (description.get("sources") or {}).get("hf")
        if not hf_source:
            return False
        folder = repo_folder_name(repo_id=hf_source, repo_type="model")
        root = _cache_directory() / folder
        snapshots = root / "snapshots"
        if not snapshots.is_dir():
            return False
        required = {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            description["model_file"],
            *description.get("additional_files", []),
        }
        metadata_path = root / TextEmbedding.METADATA_FILE
        metadata = None
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for snapshot in snapshots.iterdir():
            if not snapshot.is_dir():
                continue
            if metadata:
                records = {}
                for relative, record in metadata.items():
                    parts = relative.replace("\\", "/").split("/")
                    if len(parts) >= 3 and parts[0] == "snapshots" and parts[1] == snapshot.name:
                        records["/".join(parts[2:])] = record
                if not all(name in records for name in required):
                    continue
                valid = True
                for relative, record in records.items():
                    candidate = snapshot.joinpath(*relative.split("/"))
                    if not candidate.is_file() or candidate.stat().st_size != record.get("size"):
                        valid = False
                        break
                if valid:
                    return True
            elif all((snapshot / name).is_file() for name in required):
                return True
        return False
    except Exception:
        return False


class FastEmbedEmbeddings(Embeddings):
    def __init__(
        self,
        model_name: str = LOCAL_EMBEDDING_MODEL,
        notice: Callable[[str], None] | None = None,
    ) -> None:
        global _LOCAL_NOTICE_SHOWN
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ConfigError(
                "Local embeddings require the extra: python -m pip install -e '.[local-embeddings]'"
            ) from exc

        if not _LOCAL_NOTICE_SHOWN:
            if not _local_model_is_cached(model_name):
                size_mb = round(LOCAL_EMBEDDING_SIZE_GB * 1024)
                message = (
                    f"Downloading local embedding model {model_name} (~{size_mb} MB) once; "
                    "it is cached afterwards."
                )
                (notice or _print_notice)(message)
            _LOCAL_NOTICE_SHOWN = True

        self.model_name = model_name
        self.client = TextEmbedding(model_name=model_name)
        self.dimension = DEFAULT_DIMENSIONS.get(model_name, 384)

    def _vectors(self, texts: list[str]) -> list[list[float]]:
        return [
            [float(value) for value in vector]
            for vector in self.client.embed(list(texts))
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._vectors(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._vectors([text])[0]


def build_chat_model(config: AppConfig) -> BaseChatModel:
    if config.provider == "openrouter":
        from langchain_openai import ChatOpenAI

        key = sanitize_key(config.openrouter_key)
        if not key:
            raise ConfigError("OpenRouter API key is required")
        if not key.startswith("sk-or-"):
            raise ConfigError("OpenRouter key format is invalid")
        return ChatOpenAI(
            model=config.chat_model,
            temperature=0,
            streaming=True,
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/Takalimane/python-generative-ai-langchain-task-2-4",
                "X-Title": "Knowledge Studio",
            },
        )

    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        key = sanitize_key(config.openai_key)
        if not key:
            raise ConfigError("OpenAI API key is required")
        return ChatOpenAI(model=config.chat_model, temperature=0, streaming=True, api_key=key)

    from langchain_google_genai import ChatGoogleGenerativeAI

    key = sanitize_key(config.gemini_key)
    if not key:
        raise ConfigError("Gemini API key is required")
    return ChatGoogleGenerativeAI(
        model=config.chat_model,
        temperature=0,
        streaming=True,
        google_api_key=key,
    )


def build_embeddings(
    config: AppConfig,
    notice: Callable[[str], None] | None = None,
) -> Embeddings:
    backend = config.embedding_provider
    if backend == "auto":
        backend = "local"

    if backend == "local":
        return FastEmbedEmbeddings(notice=notice)

    if backend == "openai":
        key = sanitize_key(config.openai_key)
        if not key:
            raise ConfigError("OpenAI API key is required for OpenAI embeddings")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(api_key=key)

    if backend == "gemini":
        key = sanitize_key(config.gemini_key)
        if not key:
            raise ConfigError("Gemini API key is required for Gemini embeddings")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODELS["gemini"],
            google_api_key=key,
        )

    raise ConfigError("EMBEDDING_PROVIDER must be 'auto', 'gemini', 'openai' or 'local'")


def _embedding_key(config: AppConfig, backend: str) -> str:
    if backend == "gemini":
        return sanitize_key(config.gemini_key)
    if backend == "openai":
        return sanitize_key(config.openai_key)
    return ""


def _short_reason(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status:
        return str(status)
    text = redact_secrets(str(exc)).strip()
    first = text.splitlines()[0] if text else type(exc).__name__
    return first[:120]


def _is_embedding_unavailable(exc: Exception) -> bool:
    status = str(getattr(exc, "status_code", "") or "")
    text = f"{status} {exc}".lower()
    return (
        status in {"403", "404", "429"}
        or "403" in text
        or "404" in text
        or "429" in text
        or "free tier" in text
        or "permission" in text
        or "quota" in text
        or "rate limit" in text
    )


def _probe_cache_key(config: AppConfig, backend: str) -> tuple[str, tuple]:
    details = describe_key(_embedding_key(config, backend))
    return (
        backend,
        (
            details["length"],
            details["prefix_ok"],
            details["has_bearer_prefix"],
            details["looks_like_other_provider"],
        ),
    )


def _fallback_notice(
    label: str, reason: str, notice: Callable[[str], None] | None
) -> None:
    global _FALLBACK_NOTICE_SHOWN
    if _FALLBACK_NOTICE_SHOWN:
        return
    (notice or _print_notice)(
        f"{label} embeddings unavailable ({reason}); using local embeddings."
    )
    _FALLBACK_NOTICE_SHOWN = True


def _local_bundle(
    config: AppConfig,
    notice: Callable[[str], None] | None,
) -> EmbeddingBundle:
    embeddings = build_embeddings(replace(config, embedding_provider="local"), notice=notice)
    return EmbeddingBundle(
        embeddings=embeddings,
        spec=EmbeddingSpec("local", LOCAL_EMBEDDING_MODEL, DEFAULT_DIMENSIONS["local"]),
    )


def probe_embeddings(embeddings: Embeddings) -> int:
    vector = embeddings.embed_query("embedding probe")
    if not vector:
        raise ConfigError("embedding probe returned an empty vector")
    return len(vector)


def resolve_embeddings(
    config: AppConfig,
    requested: str | None = None,
    notice: Callable[[str], None] | None = None,
) -> EmbeddingBundle:
    env_backend = os.getenv("EMBEDDINGS_BACKEND")
    raw_choice = env_backend or requested or config.embedding_provider
    choice = str(raw_choice or "auto").strip().lower()
    if choice not in {"auto", "gemini", "openai", "local"}:
        raise ConfigError("Embeddings must be 'auto', 'gemini', 'openai' or 'local'")

    auto = choice == "auto"
    if auto:
        if _embedding_key(config, "gemini"):
            choice = "gemini"
        elif _embedding_key(config, "openai"):
            choice = "openai"
        else:
            choice = "local"

    if choice == "local":
        return _local_bundle(config, notice)

    label = "OpenAI" if choice == "openai" else "Gemini"
    if not _embedding_key(config, choice):
        if auto:
            (notice or _print_notice)("No embedding key configured; using local embeddings.")
            return _local_bundle(config, notice)
        raise ConfigError(f"{label} API key is required for embeddings")

    cache_key = _probe_cache_key(config, choice)
    cached_reason = _PROBE_FAILURES.get(cache_key)
    if cached_reason is not None:
        _fallback_notice(label, cached_reason, notice)
        return _local_bundle(config, notice)

    embeddings = build_embeddings(replace(config, embedding_provider=choice), notice=notice)
    try:
        dimension = probe_embeddings(embeddings)
    except Exception as exc:
        if not _is_embedding_unavailable(exc):
            raise ConfigError(
                f"{label} embedding probe failed: {_short_reason(exc)}"
            ) from exc
        reason = _short_reason(exc)
        _PROBE_FAILURES[cache_key] = reason
        _fallback_notice(label, reason, notice)
        return _local_bundle(config, notice)

    _PROBE_FAILURES.pop(cache_key, None)
    return EmbeddingBundle(
        embeddings=embeddings,
        spec=EmbeddingSpec(choice, EMBEDDING_MODELS[choice], dimension),
    )

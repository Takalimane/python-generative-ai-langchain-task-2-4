"""Task 2 console entry point: index documents and ask grounded questions."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from . import safe_external_text
from .config import AppConfig
from .diagnostics import (
    ConfigError,
    StageError,
    configure_console_utf8,
    friendly_error,
    install_redacting_logs,
    redact_secrets,
)
from .providers import EmbeddingBundle, build_chat_model, resolve_embeddings
from .rag import (
    INDEX_DIR,
    REBUILD_HINT,
    DocumentIndex,
    answer_from_index,
    reset_index_if_stale,
)


def _add_common_options(parser: argparse.ArgumentParser, suppress: bool = False) -> None:
    def default(value):
        return argparse.SUPPRESS if suppress else value

    parser.add_argument("--chunk-size", type=int, default=default(1000))
    parser.add_argument("--chunk-overlap", type=int, default=default(150))
    parser.add_argument("--batch-size", type=int, default=default(16))
    parser.add_argument("--top-k", type=int, default=default(4))
    parser.add_argument(
        "--max-distance",
        type=float,
        default=default(None),
        help="optional FAISS L2 distance cutoff; passages farther away are discarded",
    )
    parser.add_argument("--index-dir", default=default(str(INDEX_DIR)))
    parser.add_argument(
        "--provider",
        choices=["gemini", "openrouter", "openai"],
        default=default(None),
        help="chat provider (default: key-aware Gemini/OpenRouter/OpenAI)",
    )
    parser.add_argument("--model", default=default(None), help="chat model name")
    parser.add_argument(
        "--embeddings",
        choices=["auto", "gemini", "openai", "local"],
        default=default(None),
        help="embedding backend (default: local unless a keyed backend probes successfully)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=default(False),
        help="print full retrieved passages after the answer",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_agent_app.rag_cli",
        description="Grounded RAG over custom PDF/text documents.",
    )
    _add_common_options(parser)
    sub = parser.add_subparsers(dest="command")

    index_cmd = sub.add_parser("index", help="build a FAISS index from files")
    _add_common_options(index_cmd, suppress=True)
    index_cmd.add_argument("paths", nargs="+", help="PDF, TXT, MD or CSV files")

    ask_cmd = sub.add_parser("ask", help="answer one question from the saved index")
    _add_common_options(ask_cmd, suppress=True)
    ask_cmd.add_argument("question", nargs="+", help="question text")

    chat_cmd = sub.add_parser("chat", help="interactive question loop over the saved index")
    _add_common_options(chat_cmd, suppress=True)
    return parser


def _config(args: argparse.Namespace) -> AppConfig:
    config = AppConfig.from_env()
    provider = getattr(args, "provider", None)
    model = getattr(args, "model", None)
    embeddings = getattr(args, "embeddings", None)
    if provider:
        config = replace(config, provider=provider)
    if model:
        config = replace(config, chat_model=model)
    if embeddings:
        config = replace(config, embedding_provider=embeddings)
    return config


def _embeddings(args: argparse.Namespace) -> EmbeddingBundle:
    return resolve_embeddings(
        _config(args),
        requested=getattr(args, "embeddings", None),
        notice=lambda message: print(message, file=sys.stderr),
    )


def _stage_failure(stage: str, exc: Exception, hint: str | None = None) -> int:
    title, fallback_hint, _auth = friendly_error(exc)
    detail = redact_secrets(str(exc)).strip().splitlines()
    message = detail[0] if detail else title
    print(f"{stage} error: {message}. Hint: {hint or fallback_hint}", file=sys.stderr)
    return 1


def run_index(args: argparse.Namespace, bundle: EmbeddingBundle) -> int:
    spec = bundle.spec
    reset_index_if_stale(args.index_dir, spec)
    index = DocumentIndex(
        bundle.embeddings,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
        spec=spec,
    )
    count = index.load_files(args.paths)
    target = index.save(args.index_dir)
    print(
        f"Indexed {count} chunks into {target} "
        f"(embeddings: {spec.backend}/{spec.model}, dimension: {spec.dimension})"
    )
    return 0


def _ask(index: DocumentIndex, question: str, model, args: argparse.Namespace) -> str:
    answer, documents = answer_from_index(
        index, question, model, k=args.top_k, max_distance=args.max_distance
    )
    print(answer)
    if getattr(args, "verbose", False) and documents:
        print("Retrieved passages:")
        for number, doc in enumerate(documents, start=1):
            location = str(
                doc.metadata.get("location", doc.metadata.get("source", "unknown"))
            )
            passage = redact_secrets(safe_external_text(doc.page_content))
            print(f"[{number}] {location}: {passage}")
    return answer


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    load_dotenv()
    install_redacting_logs()
    args = build_parser().parse_args(argv)
    stage = "embedding"
    try:
        config = _config(args)
        bundle = _embeddings(args)
        print(f"chat: {config.provider}/{config.chat_model} | embeddings: {bundle.spec.backend}")

        if args.command == "index":
            return run_index(args, bundle)

        stage = "retrieval"
        if not Path(args.index_dir).is_dir():
            raise StageError(
                "retrieval",
                f"Index directory not found: {args.index_dir}. {REBUILD_HINT}",
                hint=REBUILD_HINT,
            )
        index = DocumentIndex.load(
            bundle.embeddings, args.index_dir, expected=bundle.spec
        )

        stage = "chat"
        model = build_chat_model(config)
        if args.command == "ask":
            _ask(index, " ".join(args.question), model, args)
            return 0

        print("RAG console. Type 'exit' or press Ctrl-C to quit.")
        while True:
            try:
                question = input("Ask> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("Goodbye.")
                return 0
            if question.lower() in {"exit", "quit", "q"}:
                print("Goodbye.")
                return 0
            if question:
                stage = "chat"
                _ask(index, question, model, args)
        return 0
    except StageError as exc:
        return _stage_failure(exc.stage, exc, exc.hint)
    except ConfigError as exc:
        return _stage_failure(stage, exc)
    except FileNotFoundError as exc:
        return _stage_failure(
            "retrieval", exc, "Check the document path or rebuild the index."
        )
    except Exception as exc:
        return _stage_failure(stage, exc)


if __name__ == "__main__":
    raise SystemExit(main())

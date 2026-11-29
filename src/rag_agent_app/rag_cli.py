"""Task 2 console entry point: index documents and ask grounded questions."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from .config import AppConfig
from .diagnostics import ConfigError, configure_console_utf8, install_redacting_logs
from .providers import build_chat_model, build_embeddings
from .rag import INDEX_DIR, DocumentIndex, answer_from_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_agent_app.rag_cli",
        description="Grounded RAG over custom PDF/text documents.",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--max-distance",
        type=float,
        default=None,
        help="optional FAISS L2 distance cutoff; passages farther away are discarded",
    )
    parser.add_argument("--index-dir", default=str(INDEX_DIR))
    parser.add_argument(
        "--provider",
        choices=["gemini", "openrouter", "openai"],
        help="chat provider (default: key-aware Gemini/OpenRouter/OpenAI)",
    )
    parser.add_argument("--model", help="chat model name")
    sub = parser.add_subparsers(dest="command")

    index_cmd = sub.add_parser("index", help="build a FAISS index from files")
    index_cmd.add_argument("paths", nargs="+", help="PDF, TXT, MD or CSV files")

    ask_cmd = sub.add_parser("ask", help="answer one question from the saved index")
    ask_cmd.add_argument("question", nargs="+", help="question text")

    sub.add_parser("chat", help="interactive question loop over the saved index")
    return parser


def _embeddings(args: argparse.Namespace):
    config = AppConfig.from_env()
    if args.provider:
        config = replace(config, provider=args.provider)
    if args.model:
        config = replace(config, chat_model=args.model)
    return build_embeddings(config), config


def _chat_model(config: AppConfig):
    return build_chat_model(config)


def run_index(args: argparse.Namespace, embeddings, config: AppConfig) -> int:
    index = DocumentIndex(
        embeddings,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
    )
    count = index.load_files(args.paths)
    target = index.save(args.index_dir)
    print(f"Indexed {count} chunks into {target} (embeddings: {config.embedding_provider})")
    return 0


def _ask(index: DocumentIndex, question: str, model, args: argparse.Namespace) -> str:
    answer, documents = answer_from_index(
        index, question, model, k=args.top_k, max_distance=args.max_distance
    )
    print(answer)
    if documents:
        print("Retrieved passages: " + ", ".join(
            str(doc.metadata.get("location", doc.metadata.get("source", "unknown")))
            for doc in documents
        ))
    return answer


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    load_dotenv()
    install_redacting_logs()
    args = build_parser().parse_args(argv)
    try:
        embeddings, config = _embeddings(args)
        if args.command == "index":
            return run_index(args, embeddings, config)

        if not Path(args.index_dir).is_dir():
            raise FileNotFoundError(f"index directory not found: {args.index_dir}")
        index = DocumentIndex.load(embeddings, args.index_dir)
        model = _chat_model(config)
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
                _ask(index, question, model, args)
        return 0
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"Index or document not found: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        from .diagnostics import friendly_error

        title, hint, _auth = friendly_error(exc)
        print(f"{title}. {hint}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

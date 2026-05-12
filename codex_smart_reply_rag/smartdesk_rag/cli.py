"""Command-line interface for the Codex Smart Reply RAG project."""

from __future__ import annotations

import argparse
import sys
from textwrap import shorten

from .config import get_settings
from .generation import draft_reply
from .retrieval import retrieve
from .store import build_index, collection_count, configured_csv_paths


SAMPLE_QUERY = "My VPN keeps dropping every 10 minutes after yesterday's Windows update."


def _print_matches(matches) -> None:
    for match in matches:
        print(f"\n[{match.rank}] {match.ticket_id}  score={match.score:.3f}  source={match.source_file}")
        if match.root_cause:
            print(f"    issue_type : {match.root_cause}")
        if match.product_area:
            print(f"    product    : {match.product_area}")
        print(f"    issue      : {shorten(match.customer_email, width=180, placeholder='...')}")
        print(f"    resolution : {shorten(match.resolution or 'n/a', width=180, placeholder='...')}")


def build_cmd(args) -> int:
    settings = get_settings()
    stats = build_index(settings, rebuild=args.rebuild)
    print(f"Loaded {stats['records_loaded']} ticket records")
    print(f"Collection now has {stats['vectors_in_collection']} vectors")
    return 0


def inspect_cmd(args) -> int:
    settings = get_settings()
    print(f"Data files:")
    for path in configured_csv_paths(settings):
        exists = "yes" if path.exists() else "no"
        print(f"  - {path} (exists: {exists})")
    print(f"Chroma dir: {settings.chroma_dir}")
    print(f"Collection: {settings.collection_name}")
    print(f"Vectors: {collection_count(settings)}")
    print(f"Embedding model: {settings.embed_model}")
    print(f"Anthropic model: {settings.anthropic_model}")
    print(f"Anthropic key configured: {'yes' if settings.has_anthropic_key else 'no'}")
    return 0


def search_cmd(args) -> int:
    settings = get_settings()
    matches = retrieve(settings, args.query, top_k=args.top_k)
    _print_matches(matches)
    return 0


def ask_cmd(args) -> int:
    settings = get_settings()
    result = draft_reply(settings, args.query, top_k=args.top_k)
    print("\nDRAFT")
    print("=" * 72)
    print(result.draft)
    print("\nSOURCES")
    print("=" * 72)
    _print_matches(result.matches)
    if not result.used_model:
        print("\nNote: ANTHROPIC_API_KEY is not configured, so this was generated in retrieval-only mode.")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smartdesk_rag")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Build or update the Chroma index")
    build.add_argument("--rebuild", action="store_true", help="Clear and rebuild the collection")
    build.set_defaults(func=build_cmd)

    inspect_parser = subparsers.add_parser("inspect", help="Show configured paths and collection status")
    inspect_parser.set_defaults(func=inspect_cmd)

    search = subparsers.add_parser("search", help="Retrieve matching tickets without drafting")
    search.add_argument("--query", default=SAMPLE_QUERY)
    search.add_argument("--top-k", type=int, default=None)
    search.set_defaults(func=search_cmd)

    ask = subparsers.add_parser("ask", help="Retrieve sources and draft a reply")
    ask.add_argument("--query", default=SAMPLE_QUERY)
    ask.add_argument("--top-k", type=int, default=None)
    ask.set_defaults(func=ask_cmd)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


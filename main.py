"""End-to-end demo: build the index (if needed) and draft a reply for a sample query.

Usage:
    python main.py
    python main.py --rebuild            # force rebuild of the vector index
    python main.py --query "My VPN keeps dropping every 10 minutes"
"""
import argparse
from src.config import CSV_PATH, TOP_K
from src.index_builder import build_index
from src.smart_reply import draft_reply


SAMPLE_QUERY = (
    "Hi team, I can't log in to my laptop this morning. "
    "It says my password is incorrect but I haven't changed it. "
    "I tried restarting twice. Please help — I have a client call in an hour."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild the vector index")
    parser.add_argument("--query", type=str, default=SAMPLE_QUERY, help="New customer email text")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    index = build_index(CSV_PATH, force_rebuild=args.rebuild)

    print("\n" + "=" * 70)
    print("NEW CUSTOMER EMAIL")
    print("=" * 70)
    print(args.query)

    result = draft_reply(index, args.query, top_k=args.top_k)

    print("\n" + "=" * 70)
    print(f"TOP {len(result.sources)} SIMILAR PAST TICKETS")
    print("=" * 70)
    for i, s in enumerate(result.sources, 1):
        print(f"\n[{i}] ticket_id={s.ticket_id}  score={s.score:.3f}")
        print(f"    root_cause : {s.root_cause}")
        print(f"    resolution : {s.resolution[:160]}{'...' if len(s.resolution) > 160 else ''}")

    print("\n" + "=" * 70)
    print("DRAFT REPLY (review & edit before sending)")
    print("=" * 70)
    print(result.draft)


if __name__ == "__main__":
    main()

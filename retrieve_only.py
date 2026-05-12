"""Retrieval-only smoke test — proves the RAG half works without needing Claude credits."""
from src.config import CSV_PATH
from src.index_builder import build_index
from src.smart_reply import retrieve

SAMPLE_QUERY = (
    "Hi team, I can't log in to my laptop this morning. "
    "It says my password is incorrect but I haven't changed it."
)

index = build_index(CSV_PATH, force_rebuild=False)
hits = retrieve(index, SAMPLE_QUERY, top_k=5)

print("\n=== TOP 5 SIMILAR PAST TICKETS ===")
for i, h in enumerate(hits, 1):
    print(f"\n[{i}] ticket_id={h.ticket_id}  similarity={h.score:.3f}")
    print(f"    root_cause : {h.root_cause}")
    print(f"    resolution : {h.resolution[:140]}")
    print(f"    email     : {h.customer_email[:140]}")

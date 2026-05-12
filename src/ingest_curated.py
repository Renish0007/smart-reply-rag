"""Append the curated, realistic tickets (curated_tickets.csv) to the existing
Chroma collection — WITHOUT re-embedding the 2000 synthetic vectors.

We embed a richer text for each curated ticket: the initial_message PLUS the
resolution_summary, so retrieval can match either the "sounds like" phrasing or
the "what fix worked" phrasing.

Usage:
    python -m src.ingest_curated                           # default path
    python -m src.ingest_curated path/to/curated.csv       # custom path
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings

from .config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL
from .index_builder import _embed_model, _storage_context


def _doc_for(row: pd.Series) -> Document:
    """Embed the combined text so retrieval can match question OR fix."""
    initial = str(row.get("initial_message", "") or "").strip()
    resolution = str(row.get("resolution_summary", "") or "").strip()
    first_reply = str(row.get("agent_first_reply", "") or "").strip()

    embed_text = initial
    if resolution:
        embed_text += f"\n\nRESOLUTION: {resolution}"

    metadata = {
        "ticket_id": str(row.get("ticket_id", "")),
        "root_cause": str(row.get("issue_type", "") or ""),
        "resolution": resolution,
        "agent_first_reply": first_reply,
        "product_area": str(row.get("product_area", "") or ""),
        "priority": str(row.get("priority", "") or ""),
        "source": "curated",
    }
    return Document(text=embed_text, metadata=metadata)


def ingest(csv_path: str) -> None:
    Settings.embed_model = _embed_model()
    storage_context, collection = _storage_context()
    before = collection.count()
    print(f"[ingest_curated] Chroma collection has {before} vectors before ingest")

    df = pd.read_csv(csv_path)
    print(f"[ingest_curated] Loaded {len(df)} curated tickets from {csv_path}")

    # De-dupe: don't re-add any curated ticket that's already in the collection
    existing_ids = set()
    try:
        # Chroma's get() with no IDs pulls all metadata — fine for 2040 vectors
        got = collection.get(include=["metadatas"])
        for md in (got.get("metadatas") or []):
            tid = (md or {}).get("ticket_id")
            if tid:
                existing_ids.add(tid)
    except Exception as e:
        print(f"[ingest_curated] Could not pre-check existing ticket_ids: {e}")

    to_add = df[~df["ticket_id"].astype(str).isin(existing_ids)]
    skipped = len(df) - len(to_add)
    if skipped:
        print(f"[ingest_curated] Skipping {skipped} already-ingested curated ticket(s)")
    if to_add.empty:
        print("[ingest_curated] Nothing new to ingest. Done.")
        return

    docs = [_doc_for(r) for _, r in to_add.iterrows()]
    print(f"[ingest_curated] Embedding and inserting {len(docs)} curated tickets...")
    VectorStoreIndex.from_documents(
        docs, storage_context=storage_context, show_progress=True
    )
    after = collection.count()
    print(f"[ingest_curated] Done. Collection now has {after} vectors (+{after - before})")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "curated_tickets.csv")
    ingest(path)

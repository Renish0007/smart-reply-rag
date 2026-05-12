"""Search helpers for support-ticket retrieval."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .store import get_collection, get_embedder


@dataclass(frozen=True)
class TicketMatch:
    rank: int
    ticket_id: str
    score: float
    customer_email: str
    root_cause: str
    resolution: str
    agent_first_reply: str
    product_area: str
    priority: str
    source_file: str


def _similarity_from_distance(distance: float | None) -> float:
    if distance is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - float(distance)))


def retrieve(settings: Settings, query: str, top_k: int | None = None) -> list[TicketMatch]:
    clean_query = query.strip()
    if not clean_query:
        return []

    collection = get_collection(settings)
    if collection.count() == 0:
        raise RuntimeError("The vector collection is empty. Run `python -m smartdesk_rag build` first.")

    k = top_k or settings.top_k
    embedder = get_embedder(settings.embed_model)
    query_embedding = embedder.encode([clean_query], normalize_embeddings=True, show_progress_bar=False)[0]
    result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k,
        include=["metadatas", "distances"],
    )

    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    matches: list[TicketMatch] = []

    for idx, metadata in enumerate(metadatas):
        md = metadata or {}
        distance = distances[idx] if idx < len(distances) else None
        matches.append(
            TicketMatch(
                rank=idx + 1,
                ticket_id=str(md.get("ticket_id", "")),
                score=_similarity_from_distance(distance),
                customer_email=str(md.get("customer_email", "")),
                root_cause=str(md.get("root_cause", "")),
                resolution=str(md.get("resolution", "")),
                agent_first_reply=str(md.get("agent_first_reply", "")),
                product_area=str(md.get("product_area", "")),
                priority=str(md.get("priority", "")),
                source_file=str(md.get("source_file", "")),
            )
        )
    return matches


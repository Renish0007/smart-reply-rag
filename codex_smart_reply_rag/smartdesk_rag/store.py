"""Chroma vector store management."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterator, Sequence

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from .config import Settings
from .data import TicketRecord, load_records


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def get_collection(settings: Settings):
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection(settings: Settings):
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    try:
        client.delete_collection(settings.collection_name)
    except ValueError:
        pass
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def configured_csv_paths(settings: Settings) -> list[Path]:
    paths = [settings.data_path]
    if settings.extra_data_path:
        paths.append(settings.extra_data_path)
    return paths


def _chunks(records: Sequence[TicketRecord], size: int) -> Iterator[Sequence[TicketRecord]]:
    for start in range(0, len(records), size):
        yield records[start : start + size]


def build_index(settings: Settings, rebuild: bool = False) -> dict[str, int]:
    collection = reset_collection(settings) if rebuild else get_collection(settings)
    records = load_records(configured_csv_paths(settings), sample_size=settings.sample_size)
    if not records:
        raise RuntimeError("No ticket records were loaded. Check DATA_PATH and EXTRA_DATA_PATH.")

    embedder = get_embedder(settings.embed_model)
    batch_size = max(1, settings.batch_size)

    for batch in tqdm(list(_chunks(records, batch_size)), desc="Embedding tickets"):
        documents = [record.text_for_embedding for record in batch]
        embeddings = embedder.encode(documents, normalize_embeddings=True, show_progress_bar=False)
        collection.upsert(
            ids=[record.doc_id for record in batch],
            documents=documents,
            metadatas=[record.metadata for record in batch],
            embeddings=embeddings.tolist(),
        )

    return {
        "records_loaded": len(records),
        "vectors_in_collection": collection.count(),
    }


def collection_count(settings: Settings) -> int:
    return get_collection(settings).count()

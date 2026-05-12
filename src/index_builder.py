"""Build (or load) a Chroma-backed LlamaIndex vector index."""
from __future__ import annotations
import os
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from .config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, SAMPLE_SIZE
from .data_loader import load_tickets, to_documents


def _embed_model():
    return HuggingFaceEmbedding(model_name=EMBED_MODEL)


def _storage_context():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    return StorageContext.from_defaults(vector_store=vector_store), collection


def build_index(csv_path: str, force_rebuild: bool = False) -> VectorStoreIndex:
    """Build an index from the CSV. If a non-empty collection already exists
    and force_rebuild=False, we just load it."""
    Settings.embed_model = _embed_model()
    storage_context, collection = _storage_context()

    if collection.count() > 0 and not force_rebuild:
        print(f"[index] Loading existing Chroma collection ({collection.count()} vectors)")
        return VectorStoreIndex.from_vector_store(
            storage_context.vector_store, storage_context=storage_context
        )

    if force_rebuild and collection.count() > 0:
        print("[index] Force rebuild — clearing collection")
        # simplest clean: delete & recreate
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        client.delete_collection(COLLECTION_NAME)
        storage_context, collection = _storage_context()

    df, mapping = load_tickets(csv_path)
    if SAMPLE_SIZE and SAMPLE_SIZE > 0 and len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
        print(f"[index] SAMPLE_SIZE={SAMPLE_SIZE} -> subsampled to {len(df)} tickets")
    documents = to_documents(df, mapping)
    print(f"[index] Embedding {len(documents)} documents — this can take a few minutes the first time...")
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, show_progress=True
    )
    print(f"[index] Done. Collection now has {collection.count()} vectors")
    return index


def load_index() -> VectorStoreIndex:
    Settings.embed_model = _embed_model()
    storage_context, collection = _storage_context()
    if collection.count() == 0:
        raise RuntimeError(
            "Chroma collection is empty. Run build_index(csv_path) first."
        )
    return VectorStoreIndex.from_vector_store(
        storage_context.vector_store, storage_context=storage_context
    )

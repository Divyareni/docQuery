"""
DocuQuery — Embedding + vector storage layer.

Converts text chunks into OpenAI embeddings and persists them in a local
ChromaDB collection.  The collection is keyed by (source, page, chunk_index)
so re-ingesting the same document is idempotent.

Public API
----------
store_chunks(chunks)          — embed and persist a list of Chunk objects
load_collection()             — return the ChromaDB collection for querying
similarity_search(query, k)   — return the top-k most relevant chunks
"""

import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

from src.models import Chunk

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
COLLECTION_NAME = "docuquery"
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_TOP_K = 3

# ---------------------------------------------------------------------------
# ChromaDB client (module-level singleton)
# ---------------------------------------------------------------------------

def _get_client() -> chromadb.PersistentClient:
    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def _get_collection(client: chromadb.PersistentClient | None = None) -> chromadb.Collection:
    client = client or _get_client()
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name=EMBEDDING_MODEL,
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=openai_ef,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

def store_chunks(chunks: list[Chunk]) -> None:
    """
    Embed all chunks and upsert into ChromaDB.
    Uses upsert so re-ingesting the same document is safe.
    """
    if not chunks:
        return

    collection = _get_collection()

    ids = [f"{c.source}__p{c.page}__c{c.chunk_index}" for c in chunks]
    documents = [c.text for c in chunks]
    metadatas = [
        {
            "source": c.source,
            "page": c.page,
            "ocr_confidence": c.ocr_confidence,
            "chunk_index": c.chunk_index,
        }
        for c in chunks
    ]

    # ChromaDB's OpenAI embedding function handles batching internally
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)


# ---------------------------------------------------------------------------
# Retrieve
# ---------------------------------------------------------------------------

def load_collection() -> chromadb.Collection:
    """Return the ChromaDB collection (creates it if not present)."""
    return _get_collection()


def similarity_search(query: str, k: int = DEFAULT_TOP_K) -> list[dict]:
    """
    Retrieve the top-k chunks most semantically similar to *query*.

    Returns a list of dicts:
        {text, source, page, ocr_confidence, chunk_index, distance}
    """
    collection = _get_collection()

    results = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 0),
                "ocr_confidence": meta.get("ocr_confidence", 1.0),
                "chunk_index": meta.get("chunk_index", 0),
                "distance": round(dist, 4),
            }
        )

    return hits

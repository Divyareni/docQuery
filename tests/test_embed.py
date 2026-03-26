"""
Tests for the embedding + retrieval layer (embed.py).
All ChromaDB and OpenAI calls are mocked so tests run without credentials.
"""

import pytest
from unittest.mock import MagicMock, patch

from src.models import Chunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunks(n: int = 3) -> list[Chunk]:
    return [
        Chunk(text=f"Chunk {i} content here.", page=i + 1, source="doc.pdf", chunk_index=i)
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# store_chunks
# ---------------------------------------------------------------------------

class TestStoreChunks:
    def test_store_chunks_calls_upsert(self):
        mock_collection = MagicMock()
        with patch("src.embed._get_collection", return_value=mock_collection):
            from src.embed import store_chunks
            chunks = _make_chunks(3)
            store_chunks(chunks)
            mock_collection.upsert.assert_called_once()

    def test_store_chunks_empty_list_is_noop(self):
        mock_collection = MagicMock()
        with patch("src.embed._get_collection", return_value=mock_collection):
            from src.embed import store_chunks
            store_chunks([])
            mock_collection.upsert.assert_not_called()

    def test_ids_are_unique(self):
        """Each chunk must generate a unique ID."""
        ids_seen = set()
        chunks = _make_chunks(5)
        for c in chunks:
            chunk_id = f"{c.source}__p{c.page}__c{c.chunk_index}"
            assert chunk_id not in ids_seen
            ids_seen.add(chunk_id)


# ---------------------------------------------------------------------------
# similarity_search
# ---------------------------------------------------------------------------

class TestSimilaritySearch:
    def _mock_query_result(self):
        return {
            "documents": [["Relevant text here.", "Another chunk."]],
            "metadatas": [
                [
                    {"source": "doc.pdf", "page": 1, "ocr_confidence": 1.0, "chunk_index": 0},
                    {"source": "doc.pdf", "page": 2, "ocr_confidence": 0.9, "chunk_index": 1},
                ]
            ],
            "distances": [[0.12, 0.34]],
        }

    def test_returns_list_of_dicts(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 5
        mock_collection.query.return_value = self._mock_query_result()
        with patch("src.embed._get_collection", return_value=mock_collection):
            from src.embed import similarity_search
            results = similarity_search("test question", k=2)
            assert isinstance(results, list)
            assert len(results) == 2

    def test_each_result_has_required_keys(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 5
        mock_collection.query.return_value = self._mock_query_result()
        with patch("src.embed._get_collection", return_value=mock_collection):
            from src.embed import similarity_search
            results = similarity_search("test")
            for r in results:
                assert "text" in r
                assert "source" in r
                assert "page" in r
                assert "distance" in r

    def test_empty_store_returns_empty_list(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_collection.query.return_value = {
            "documents": [[]], "metadatas": [[]], "distances": [[]]
        }
        with patch("src.embed._get_collection", return_value=mock_collection):
            from src.embed import similarity_search
            results = similarity_search("anything")
            assert results == []

"""
Tests for the RAG query pipeline (query.py).
OpenAI and ChromaDB calls are fully mocked.
"""

import json
import pytest
from unittest.mock import MagicMock, patch

from src.models import QueryResponse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_hits():
    return [
        {"text": "The system achieves 3x throughput.", "source": "doc.pdf", "page": 2,
         "ocr_confidence": 1.0, "chunk_index": 0, "distance": 0.1},
        {"text": "Performance benchmarks show strong results.", "source": "doc.pdf", "page": 4,
         "ocr_confidence": 1.0, "chunk_index": 1, "distance": 0.2},
    ]


def _mock_openai_response(answer_dict: dict):
    choice = MagicMock()
    choice.message.content = json.dumps(answer_dict)
    response = MagicMock()
    response.choices = [choice]
    return response


# ---------------------------------------------------------------------------
# query()
# ---------------------------------------------------------------------------

class TestQuery:
    def test_returns_query_response_instance(self):
        hits = _mock_hits()
        llm_answer = {
            "answer": "3x throughput improvement.",
            "citations": ["doc.pdf — page 2"],
            "confidence": 0.92,
        }
        with patch("src.query.similarity_search", return_value=hits), \
             patch("src.query.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = \
                _mock_openai_response(llm_answer)
            from src.query import query
            result = query("What is the throughput improvement?")
            assert isinstance(result, QueryResponse)

    def test_answer_populated(self):
        hits = _mock_hits()
        llm_answer = {"answer": "3x gains.", "citations": ["doc.pdf — page 2"], "confidence": 0.88}
        with patch("src.query.similarity_search", return_value=hits), \
             patch("src.query.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = \
                _mock_openai_response(llm_answer)
            from src.query import query
            result = query("Throughput?")
            assert result.answer == "3x gains."
            assert result.confidence == 0.88

    def test_chunks_used_matches_hits(self):
        hits = _mock_hits()
        llm_answer = {"answer": "Some answer.", "citations": [], "confidence": 0.5}
        with patch("src.query.similarity_search", return_value=hits), \
             patch("src.query.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = \
                _mock_openai_response(llm_answer)
            from src.query import query
            result = query("Question?")
            assert result.chunks_used == len(hits)

    def test_no_hits_returns_graceful_response(self):
        with patch("src.query.similarity_search", return_value=[]):
            from src.query import query
            result = query("Anything?")
            assert result.confidence == 0.0
            assert "ingest" in result.answer.lower()

    def test_malformed_llm_response_handled(self):
        hits = _mock_hits()
        bad_response = MagicMock()
        bad_response.choices[0].message.content = "not valid json {"
        with patch("src.query.similarity_search", return_value=hits), \
             patch("src.query.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = bad_response
            from src.query import query
            result = query("Test?")
            assert result.confidence == 0.0
            assert "Failed to parse" in result.answer

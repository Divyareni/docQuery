"""
Tests for the ingestion pipeline (ingest.py).
These tests run without an OpenAI key — they only cover local parsing logic.
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.ingest import load_pdf, chunk_text, ingest
from src.models import Chunk


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_PDF = Path("data/sample.pdf")


# ---------------------------------------------------------------------------
# load_pdf
# ---------------------------------------------------------------------------

class TestLoadPdf:
    def test_returns_list_of_dicts(self):
        if not SAMPLE_PDF.exists():
            pytest.skip("sample.pdf not present")
        pages, _ = load_pdf(str(SAMPLE_PDF))
        assert isinstance(pages, list)
        assert len(pages) > 0

    def test_each_page_has_required_keys(self):
        if not SAMPLE_PDF.exists():
            pytest.skip("sample.pdf not present")
        pages, _ = load_pdf(str(SAMPLE_PDF))
        for p in pages:
            assert "page" in p
            assert "text" in p
            assert "ocr_confidence" in p

    def test_page_numbers_start_at_one(self):
        if not SAMPLE_PDF.exists():
            pytest.skip("sample.pdf not present")
        pages, _ = load_pdf(str(SAMPLE_PDF))
        assert pages[0]["page"] == 1

    def test_ocr_confidence_in_range(self):
        if not SAMPLE_PDF.exists():
            pytest.skip("sample.pdf not present")
        pages, _ = load_pdf(str(SAMPLE_PDF))
        for p in pages:
            assert 0.0 <= p["ocr_confidence"] <= 1.0


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------

class TestChunkText:
    def _make_pages(self, text: str, conf: float = 1.0) -> list[dict]:
        return [{"page": 1, "text": text, "ocr_confidence": conf}]

    def test_basic_chunking_produces_chunks(self):
        pages = self._make_pages("A" * 1200)
        chunks, skipped = chunk_text(pages, "test.pdf", chunk_size=500, overlap=50)
        assert len(chunks) > 0
        assert skipped == 0

    def test_chunk_size_respected(self):
        pages = self._make_pages("B" * 2000)
        chunks, _ = chunk_text(pages, "test.pdf", chunk_size=500, overlap=0)
        for c in chunks:
            assert len(c.text) <= 500

    def test_low_confidence_chunks_skipped(self):
        pages = self._make_pages("X" * 1000, conf=0.3)
        chunks, skipped = chunk_text(pages, "test.pdf", chunk_size=500, overlap=0)
        assert len(chunks) == 0
        assert skipped > 0

    def test_chunks_are_chunk_instances(self):
        pages = self._make_pages("Hello world! " * 100)
        chunks, _ = chunk_text(pages, "test.pdf")
        for c in chunks:
            assert isinstance(c, Chunk)

    def test_source_filename_preserved(self):
        pages = self._make_pages("Content " * 100)
        chunks, _ = chunk_text(pages, "/path/to/mydoc.pdf")
        for c in chunks:
            assert c.source == "mydoc.pdf"

    def test_empty_text_produces_no_chunks(self):
        pages = self._make_pages("")
        chunks, _ = chunk_text(pages, "empty.pdf")
        assert chunks == []

    def test_chunk_indices_are_sequential(self):
        pages = self._make_pages("Z" * 3000)
        chunks, _ = chunk_text(pages, "test.pdf", chunk_size=500, overlap=0)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i


# ---------------------------------------------------------------------------
# ingest (integration — mocked embed)
# ---------------------------------------------------------------------------

class TestIngest:
    def test_ingest_no_persist_returns_response(self):
        if not SAMPLE_PDF.exists():
            pytest.skip("sample.pdf not present")
        result = ingest(str(SAMPLE_PDF), persist=False)
        assert result.pages_loaded > 0
        assert result.source == "sample.pdf"

    def test_ingest_calls_store_chunks_when_persist_true(self):
        if not SAMPLE_PDF.exists():
            pytest.skip("sample.pdf not present")
        with patch("src.ingest.store_chunks") as mock_store:
            ingest(str(SAMPLE_PDF), persist=True)
            mock_store.assert_called_once()

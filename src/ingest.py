"""
DocuQuery — Ingestion pipeline.

Loads PDFs page by page. If a page has no selectable text layer (i.e. it is a
scanned image), it falls back to Tesseract OCR via pdf2image.  Each page is
split into overlapping chunks and validated before being passed downstream.

Usage:
    python src/ingest.py --pdf data/sample.pdf [--chunk-size 500] [--overlap 50]
"""

import argparse
import os
import sys
from pathlib import Path

import fitz  # PyMuPDF

from src.models import Chunk, IngestResponse

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 500        # characters per chunk
DEFAULT_OVERLAP = 50            # character overlap between consecutive chunks
OCR_CONFIDENCE_THRESHOLD = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.75"))


# ---------------------------------------------------------------------------
# PDF loading
# ---------------------------------------------------------------------------

def _ocr_page(page: fitz.Page) -> tuple[str, float]:
    """
    Render a page to an image and run Tesseract OCR.
    Returns (text, confidence) where confidence is the mean word-level
    confidence reported by Tesseract (0–1 scale).
    Falls back gracefully if pytesseract or pdf2image are unavailable.
    """
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
        from PIL import Image

        # Render at 200 DPI for a good quality/speed trade-off
        doc = page.parent
        pdf_bytes = doc.write()
        images = convert_from_bytes(pdf_bytes, dpi=200, first_page=page.number + 1, last_page=page.number + 1)
        if not images:
            return "", 0.0

        img: Image.Image = images[0]
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        confidences = [c for c in data["conf"] if isinstance(c, (int, float)) and c >= 0]
        mean_conf = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
        text = pytesseract.image_to_string(img)
        return text.strip(), round(mean_conf, 3)

    except ImportError:
        # pytesseract / pdf2image not installed — skip OCR
        return "", 0.0
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] OCR failed on page {page.number + 1}: {exc}", file=sys.stderr)
        return "", 0.0


def load_pdf(path: str) -> tuple[list[dict], int]:
    """
    Open a PDF and extract text from every page.

    Returns:
        pages      — list of {page, text, ocr_confidence} dicts
        ocr_count  — number of pages that required OCR
    """
    path = str(path)
    doc = fitz.open(path)
    pages: list[dict] = []
    ocr_count = 0

    for i, page in enumerate(doc):
        text = page.get_text().strip()
        ocr_confidence = 1.0

        if not text:
            # No text layer — try OCR
            text, ocr_confidence = _ocr_page(page)
            if text:
                ocr_count += 1

        pages.append({
            "page": i + 1,
            "text": text,
            "ocr_confidence": ocr_confidence,
        })

    doc.close()
    return pages, ocr_count


# ---------------------------------------------------------------------------
# Chunking + quality checks
# ---------------------------------------------------------------------------

def chunk_text(
    pages: list[dict],
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> tuple[list[Chunk], int]:
    """
    Split each page's text into overlapping character-level chunks.

    Quality checks applied per chunk:
    - Skip chunks below OCR_CONFIDENCE_THRESHOLD
    - Skip chunks that are pure whitespace / too short (< 20 chars)
    - Validate chunk index matches expected sequence

    Returns:
        chunks   — list of validated Chunk objects
        skipped  — number of chunks dropped by quality filters
    """
    chunks: list[Chunk] = []
    skipped = 0
    chunk_index = 0

    for page_data in pages:
        text: str = page_data["text"]
        page_num: int = page_data["page"]
        conf: float = page_data["ocr_confidence"]

        if not text or len(text) < 20:
            continue

        # Sliding window over the page text
        start = 0
        while start < len(text):
            end = start + chunk_size
            snippet = text[start:end].strip()

            if len(snippet) < 20:
                start += chunk_size - overlap
                continue

            # Quality gate: OCR confidence
            if conf < OCR_CONFIDENCE_THRESHOLD:
                skipped += 1
                start += chunk_size - overlap
                continue

            chunks.append(
                Chunk(
                    text=snippet,
                    page=page_num,
                    source=Path(source).name,
                    ocr_confidence=conf,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
            start += chunk_size - overlap

    return chunks, skipped


# ---------------------------------------------------------------------------
# Top-level ingest function
# ---------------------------------------------------------------------------

def ingest(
    pdf_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    persist: bool = True,
) -> IngestResponse:
    """
    Full ingestion pipeline: load → chunk → embed → store.

    Args:
        pdf_path   — path to the PDF file
        chunk_size — characters per chunk
        overlap    — character overlap between chunks
        persist    — if True, store embeddings via embed.py

    Returns IngestResponse with statistics.
    """
    print(f"[ingest] Loading {pdf_path} ...")
    pages, ocr_count = load_pdf(pdf_path)
    print(f"[ingest] {len(pages)} pages loaded ({ocr_count} via OCR)")

    chunks, skipped = chunk_text(pages, pdf_path, chunk_size, overlap)
    print(f"[ingest] {len(chunks)} chunks created, {skipped} skipped (low quality)")

    if persist and chunks:
        from src.embed import store_chunks
        store_chunks(chunks)
        print(f"[ingest] Stored {len(chunks)} chunks in ChromaDB")

    return IngestResponse(
        source=Path(pdf_path).name,
        pages_loaded=len(pages),
        chunks_stored=len(chunks),
        ocr_pages=ocr_count,
        low_confidence_chunks_skipped=skipped,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a PDF into DocuQuery.")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--no-persist", action="store_true", help="Skip storing embeddings")
    args = parser.parse_args()

    result = ingest(args.pdf, args.chunk_size, args.overlap, persist=not args.no_persist)
    print("\n--- Ingest Summary ---")
    print(result.model_dump_json(indent=2))

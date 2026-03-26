# DocuQuery — Intelligent Document Q&A Pipeline

A production-grade RAG pipeline that ingests PDFs (digital + scanned), embeds content into a vector store, and answers natural-language questions with source citations.

## Architecture

```
PDF Input → Ingest (PyMuPDF + Tesseract OCR) → Chunk + Quality Check
                                                        ↓
                                              Embed (OpenAI) → ChromaDB
                                                        ↓
                                     Query → Retrieve top-k → LLM (GPT-4o)
                                                        ↓
                                         Answer + Citations + Confidence
```

## Features

- PDF ingestion via PyMuPDF with Tesseract OCR fallback for scanned documents
- Text chunking with automated data quality checks (chunk integrity, OCR confidence scoring)
- OpenAI embeddings stored in ChromaDB for persistent semantic retrieval
- LangChain RAG chain with structured Pydantic output (answer + citations + confidence score)
- FastAPI backend exposing `/ingest` and `/query` endpoints
- Full Pytest coverage + GitHub Actions CI/CD
- Dockerised for reproducible local and cloud deployment

## Quickstart

```bash
git clone https://github.com/Divyareni/docQuery
cd docQuery
cp .env.example .env        # add your OPENAI_API_KEY
pip install -r requirements.txt

# Ingest a PDF
python src/ingest.py --pdf data/sample.pdf

# Query it
python src/query.py --question "What are the key findings?"

# Or run the API
uvicorn src.api:app --reload
```

## Example Output

```json
{
  "answer": "The key findings indicate a 23% improvement in throughput when using async pipelines.",
  "citations": ["sample.pdf — page 3", "sample.pdf — page 7"],
  "confidence": 0.91
}
```

## Tech Stack

| Layer | Technology |
|---|---|
| PDF extraction | PyMuPDF (`fitz`) |
| OCR fallback | Tesseract + `pytesseract` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | ChromaDB |
| LLM | GPT-4o via LangChain |
| Output validation | Pydantic v2 |
| API | FastAPI |
| Testing | Pytest |
| CI/CD | GitHub Actions |
| Containerisation | Docker + Docker Compose |

## Project Structure

```
src/
  ingest.py       # PDF loading, OCR fallback, chunking, quality checks
  embed.py        # OpenAI embeddings + ChromaDB storage
  query.py        # RAG retrieval + LLM answer generation
  api.py          # FastAPI backend
  models.py       # Pydantic models
prompts/
  system.txt      # System prompt for the Q&A LLM
  grounding.txt   # Anti-hallucination and citation grounding rules
tests/
  test_ingest.py
  test_embed.py
  test_query.py
data/
  sample.pdf      # Public-domain PDF for local testing
```

## Running Tests

```bash
pytest tests/ -v
```

## Docker

```bash
docker-compose up --build
```

Then POST to `http://localhost:8000/ingest` and `http://localhost:8000/query`.

## Environment Variables

See `.env.example` for all required variables.

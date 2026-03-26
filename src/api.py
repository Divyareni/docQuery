"""
DocuQuery — FastAPI backend.

Endpoints:
    POST /ingest     — upload a PDF and ingest it into the vector store
    POST /query      — ask a question against ingested documents
    GET  /health     — liveness check

Run:
    uvicorn src.api:app --reload
"""

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.ingest import ingest
from src.models import IngestResponse, QueryResponse
from src.query import query as run_query

app = FastAPI(
    title="DocuQuery",
    description="Intelligent Document Q&A via RAG",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file and ingest it into the vector store.
    Accepts multipart/form-data with field name 'file'.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()

    # Write to a temp file — ingest pipeline expects a path
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        result = ingest(tmp_path)
        result.source = file.filename   # Override temp filename with original
        return result
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/query", response_model=QueryResponse)
def query_documents(req: QueryRequest):
    """
    Ask a natural-language question against all ingested documents.
    Returns a grounded answer with citations and confidence score.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    return run_query(req.question, top_k=req.top_k)

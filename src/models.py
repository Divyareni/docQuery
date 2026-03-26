"""
Shared Pydantic models for DocuQuery.
"""

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    text: str
    page: int
    source: str
    ocr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    chunk_index: int = 0


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    chunks_used: int = 0


class IngestResponse(BaseModel):
    source: str
    pages_loaded: int
    chunks_stored: int
    ocr_pages: int
    low_confidence_chunks_skipped: int

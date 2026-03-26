"""
DocuQuery — RAG query pipeline.

Retrieves the top-k most relevant chunks from ChromaDB and passes them to
GPT-4o with a grounded system prompt.  The model is instructed to respond
only with a JSON object matching QueryResponse, so the output is validated
through Pydantic before being returned to the caller.

Usage:
    python src/query.py --question "What are the key findings?"
"""

import argparse
import json
import os
from pathlib import Path

from openai import OpenAI

from src.embed import similarity_search
from src.models import QueryResponse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LLM_MODEL = "gpt-4o"
DEFAULT_TOP_K = 3
PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def _load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return ""


def _build_system_prompt() -> str:
    system = _load_prompt("system.txt")
    grounding = _load_prompt("grounding.txt")
    if grounding:
        system = f"{system}\n\n--- Grounding Rules ---\n{grounding}"
    return system


# ---------------------------------------------------------------------------
# Core query function
# ---------------------------------------------------------------------------

def query(question: str, top_k: int = DEFAULT_TOP_K) -> QueryResponse:
    """
    Run a RAG query against the ingested document store.

    Steps:
    1. Embed the question and retrieve top-k chunks from ChromaDB
    2. Build a context block from the chunks with source citations
    3. Call GPT-4o with the system prompt + context + question
    4. Parse and validate the JSON response into a QueryResponse

    Args:
        question — natural language question
        top_k    — number of chunks to retrieve (default 3)

    Returns QueryResponse(answer, citations, confidence, chunks_used)
    """
    # --- Retrieval ---
    hits = similarity_search(question, k=top_k)

    if not hits:
        return QueryResponse(
            answer="No documents have been ingested yet. Please run ingest first.",
            citations=[],
            confidence=0.0,
            chunks_used=0,
        )

    # --- Build context block ---
    context_parts = []
    for i, hit in enumerate(hits):
        citation = f"{hit['source']} — page {hit['page']}"
        context_parts.append(f"[{i + 1}] ({citation})\n{hit['text']}")

    context_block = "\n\n".join(context_parts)

    user_message = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}"
    )

    # --- LLM call ---
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    system_prompt = _build_system_prompt()

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )

    raw = response.choices[0].message.content or "{}"

    # --- Parse + validate ---
    try:
        data = json.loads(raw)
        return QueryResponse(
            answer=data.get("answer", "No answer returned."),
            citations=data.get("citations", []),
            confidence=float(data.get("confidence", 0.0)),
            chunks_used=len(hits),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        return QueryResponse(
            answer=f"Failed to parse model response: {exc}\n\nRaw: {raw}",
            citations=[],
            confidence=0.0,
            chunks_used=len(hits),
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the DocuQuery pipeline.")
    parser.add_argument("--question", required=True, help="Question to ask")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    result = query(args.question, top_k=args.top_k)
    print(result.model_dump_json(indent=2))

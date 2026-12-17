"""FastAPI application exposing the Pitch Deck Number Checker endpoint."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from pitch_deck_checker.checker import analyze_pitch_deck
from pitch_deck_checker.models import DeckAnalysisReport, RetrievedChunk
from pitch_deck_checker.vector_store import DEFAULT_EMBEDDING_MODEL, FaissChunkStore

app = FastAPI(
    title="Pitch Deck Number Checker",
    description=(
        "Extracts text from startup pitch deck PDFs, indexes slide chunks in FAISS "
        "using local sentence-transformers embeddings, extracts key metrics "
        "(revenue, users, market size, funding ask), and flags cross-slide inconsistencies."
    ),
    version="0.1.0",
)

# Keeps the latest analyzed deck's FAISS store for optional ad-hoc semantic queries.
_LAST_STORE: Optional[FaissChunkStore] = None


class SearchResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "embedding_model": DEFAULT_EMBEDDING_MODEL}


@app.post("/analyze", response_model=DeckAnalysisReport)
async def analyze_deck_endpoint(
    file: UploadFile = File(..., description="Startup pitch deck PDF file"),
    chunk_size: int = Query(450, ge=100, le=2000),
    chunk_overlap: int = Query(80, ge=0, le=500),
) -> DeckAnalysisReport:
    """Upload a pitch deck PDF to extract key metrics and flag cross-slide inconsistencies."""
    global _LAST_STORE

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        if file.content_type not in {"application/pdf", "application/x-pdf"}:
            raise HTTPException(status_code=400, detail="Uploaded file must be a PDF.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    try:
        report, store = analyze_pitch_deck(
            source=pdf_bytes,
            filename=file.filename or "uploaded_deck.pdf",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to analyze PDF: {exc}") from exc

    _LAST_STORE = store
    return report


@app.get("/search", response_model=SearchResponse)
def search_last_deck(
    query: str = Query(..., min_length=2, description="Semantic query over indexed slide chunks"),
    top_k: int = Query(5, ge=1, le=25),
) -> SearchResponse:
    """Query the FAISS index of the most recently analyzed pitch deck."""
    if _LAST_STORE is None or _LAST_STORE.size == 0:
        raise HTTPException(
            status_code=404,
            detail="No deck has been analyzed yet. POST a PDF to /analyze first.",
        )
    results = _LAST_STORE.search(query=query, top_k=top_k)
    return SearchResponse(query=query, results=results)

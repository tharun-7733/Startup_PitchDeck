"""End-to-end pitch deck analysis pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from pitch_deck_checker.chunker import chunk_slides
from pitch_deck_checker.consistency import detect_inconsistencies
from pitch_deck_checker.models import DeckAnalysisReport, MetricCategory
from pitch_deck_checker.number_extractor import extract_key_numbers
from pitch_deck_checker.pdf_extractor import extract_slides_from_pdf
from pitch_deck_checker.vector_store import (
    DEFAULT_EMBEDDING_MODEL,
    FaissChunkStore,
    TextEmbedder,
    get_embedder,
)


def analyze_pitch_deck(
    source: Union[str, Path, bytes],
    filename: str | None = None,
    embedder: TextEmbedder | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> tuple[DeckAnalysisReport, FaissChunkStore]:
    """Extract PDF text, chunk slides, index in FAISS, extract metrics, and flag inconsistencies."""
    if filename is None:
        filename = Path(source).name if isinstance(source, (str, Path)) else "uploaded_deck.pdf"

    slides = extract_slides_from_pdf(source)
    chunks = chunk_slides(slides, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    active_embedder = embedder or get_embedder(model_name=model_name)
    store = FaissChunkStore(embedder=active_embedder)
    store.add_chunks(chunks)

    key_numbers = extract_key_numbers(store)
    inconsistencies = detect_inconsistencies(key_numbers)

    total_extracted = sum(len(v) for v in key_numbers.values())
    summary = {
        "total_numbers_found": total_extracted,
        "revenue_mentions": len(key_numbers[MetricCategory.REVENUE]),
        "users_mentions": len(key_numbers[MetricCategory.USERS]),
        "market_size_mentions": len(key_numbers[MetricCategory.MARKET_SIZE]),
        "funding_ask_mentions": len(key_numbers[MetricCategory.FUNDING_ASK]),
        "inconsistencies_found": len(inconsistencies),
        "high_severity_issues": sum(1 for i in inconsistencies if i.severity == "high"),
    }

    report = DeckAnalysisReport(
        filename=filename,
        total_slides=len(slides),
        total_chunks=len(chunks),
        embedding_model=active_embedder.model_name,
        faiss_index_size=store.size,
        key_numbers=key_numbers,
        inconsistencies=inconsistencies,
        summary=summary,
    )
    return report, store

"""Automated tests for Pitch Deck Number Checker."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from pitch_deck_checker.api import app
from pitch_deck_checker.checker import analyze_pitch_deck
from pitch_deck_checker.chunker import chunk_slides
from pitch_deck_checker.models import MetricCategory, SlideText
from pitch_deck_checker.pdf_extractor import extract_slides_from_pdf
from pitch_deck_checker.vector_store import FaissChunkStore, get_embedder


def _make_pdf_bytes(slides: list[str]) -> bytes:
    doc = pymupdf.open()
    for idx, body in enumerate(slides, start=1):
        page = doc.new_page(width=960, height=540)
        page.insert_text((50, 60), f"Slide {idx}", fontsize=20, fontname="helv")
        y = 100
        for line in body.splitlines():
            page.insert_text((50, y), line, fontsize=12, fontname="helv")
            y += 26
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_extraction_and_chunking(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "Executive Summary\nARR: $1.2M\n50,000 active users\nRaising $2.5M Seed",
            "Market Opportunity\nTAM: $40B\nSAM: $10B\nSOM: $1.2B\n" + ("Additional market context. " * 25),
        ]
    )
    pdf_path = tmp_path / "deck.pdf"
    pdf_path.write_bytes(pdf_bytes)

    slides = extract_slides_from_pdf(pdf_path)
    assert len(slides) == 2
    assert slides[0].slide_number == 1
    assert "ARR: $1.2M" in slides[0].text

    chunks = chunk_slides(slides, chunk_size=220, chunk_overlap=40)
    assert len(chunks) >= 3
    assert all(c.slide_number in {1, 2} for c in chunks)
    assert any(c.slide_number == 2 and c.chunk_index >= 1 for c in chunks)


def test_faiss_store_indexes_and_retrieves() -> None:
    embedder = get_embedder()
    store = FaissChunkStore(embedder=embedder)
    slides = [
        SlideText(slide_number=1, text="Current ARR is $2.0M with 100,000 active users."),
        SlideText(slide_number=2, text="Total Addressable Market (TAM) is $60B globally."),
        SlideText(slide_number=3, text="We are raising a $4.0M Seed round."),
    ]
    chunks = chunk_slides(slides)
    store.add_chunks(chunks)

    assert store.size == 3
    market_hits = store.search("TAM total addressable market size", top_k=1)
    assert len(market_hits) == 1
    assert market_hits[0].chunk.slide_number == 2


def test_sample_inconsistent_deck_flags_all_issues() -> None:
    sample_pdf = Path(__file__).resolve().parent.parent / "samples" / "sample_pitch_deck.pdf"
    report, _ = analyze_pitch_deck(sample_pdf)

    assert report.total_slides == 10
    assert report.faiss_index_size == report.total_chunks
    assert len(report.key_numbers[MetricCategory.REVENUE]) >= 5
    assert len(report.key_numbers[MetricCategory.USERS]) >= 4
    assert len(report.key_numbers[MetricCategory.MARKET_SIZE]) >= 4
    assert len(report.key_numbers[MetricCategory.FUNDING_ASK]) == 2

    issue_keys = {(i.category, i.sub_metric, i.issue_type) for i in report.inconsistencies}
    assert (MetricCategory.USERS, "active_users", "cross_slide_mismatch") in issue_keys
    assert (MetricCategory.MARKET_SIZE, "tam", "cross_slide_mismatch") in issue_keys
    assert (MetricCategory.FUNDING_ASK, "funding_ask", "cross_slide_mismatch") in issue_keys
    assert (MetricCategory.REVENUE, "arr_vs_mrr", "arr_mrr_mismatch") in issue_keys
    assert len(report.inconsistencies) == 4


def test_consistent_deck_has_zero_inconsistencies() -> None:
    consistent_pdf = Path(__file__).resolve().parent.parent / "samples" / "consistent_pitch_deck.pdf"
    report, _ = analyze_pitch_deck(consistent_pdf)

    assert report.total_slides == 4
    assert report.inconsistencies == []


def test_logical_hierarchy_contradictions_flagged() -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "Market Size\nTAM: $20B\nSAM: $35B",
            "User Funnel\nTotal users: 50,000 users\nPaying customers: 75,000 paying customers",
        ]
    )
    report, _ = analyze_pitch_deck(pdf_bytes, filename="contradictions.pdf")

    types = {(i.category, i.sub_metric, i.issue_type) for i in report.inconsistencies}
    assert (MetricCategory.MARKET_SIZE, "tam_vs_sam", "logical_contradiction") in types
    assert (MetricCategory.USERS, "total_users_vs_paying_customers", "logical_contradiction") in types


def test_fastapi_endpoints() -> None:
    sample_pdf = Path(__file__).resolve().parent.parent / "samples" / "sample_pitch_deck.pdf"
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    with sample_pdf.open("rb") as f:
        resp = client.post(
            "/analyze",
            files={"file": ("sample_pitch_deck.pdf", f, "application/pdf")},
        )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["filename"] == "sample_pitch_deck.pdf"
    assert payload["total_slides"] == 10
    assert payload["summary"]["inconsistencies_found"] == 4

    search_resp = client.get("/search", params={"query": "seed round funding ask", "top_k": 2})
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert len(search_data["results"]) == 2
    assert search_data["results"][0]["chunk"]["slide_number"] in {1, 10}


def test_fastapi_rejects_non_pdf() -> None:
    client = TestClient(app)
    resp = client.post(
        "/analyze",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert resp.status_code == 400

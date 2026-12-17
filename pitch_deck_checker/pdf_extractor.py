"""PDF text extraction utilities for startup pitch decks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

import pymupdf
from pypdf import PdfReader

from pitch_deck_checker.models import SlideText


def _clean_slide_text(raw_text: str) -> str:
    """Normalize whitespace while preserving line breaks for structured slide text."""
    lines = []
    for line in raw_text.splitlines():
        normalized = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if normalized:
            lines.append(normalized)
    return "\n".join(lines)


def extract_slides_from_pdf(source: Union[str, Path, bytes]) -> list[SlideText]:
    """Extract per-slide text from a PDF file path or raw PDF bytes.

    Uses PyMuPDF (`fitz`) as the primary extractor for clean layout-ordered text,
    with `pypdf` as a fallback if a page yields empty text under PyMuPDF.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        pdf_bytes = path.read_bytes()
    else:
        pdf_bytes = source

    if not pdf_bytes:
        raise ValueError("PDF input is empty.")

    slides: list[SlideText] = []
    pypdf_reader: PdfReader | None = None

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        if doc.page_count == 0:
            raise ValueError("PDF contains zero pages.")

        for idx, page in enumerate(doc, start=1):
            text = _clean_slide_text(page.get_text("text") or "")
            if not text:
                if pypdf_reader is None:
                    from io import BytesIO

                    pypdf_reader = PdfReader(BytesIO(pdf_bytes))
                if idx - 1 < len(pypdf_reader.pages):
                    fallback_text = pypdf_reader.pages[idx - 1].extract_text() or ""
                    text = _clean_slide_text(fallback_text)

            slides.append(SlideText(slide_number=idx, text=text))

    return slides

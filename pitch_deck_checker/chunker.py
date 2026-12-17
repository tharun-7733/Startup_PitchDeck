"""Slide-aware text chunking for pitch deck embeddings."""

from __future__ import annotations

from pitch_deck_checker.models import Chunk, SlideText


def chunk_slides(
    slides: list[SlideText],
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Split each slide's text into overlapping chunks while preserving slide metadata.

    Prefers splitting on newline/sentence boundaries so numeric metrics and their
    surrounding labels stay together in the same chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    chunks: list[Chunk] = []

    for slide in slides:
        text = slide.text.strip()
        if not text:
            continue

        if len(text) <= chunk_size:
            chunks.append(
                Chunk(
                    chunk_id=f"s{slide.slide_number}_c0",
                    slide_number=slide.slide_number,
                    chunk_index=0,
                    text=text,
                    char_start=0,
                    char_end=len(text),
                )
            )
            continue

        start = 0
        chunk_idx = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                # Prefer breaking at a newline, then sentence end, then whitespace.
                split_at = _find_natural_break(text, start, end)
                if split_at > start:
                    end = split_at

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        chunk_id=f"s{slide.slide_number}_c{chunk_idx}",
                        slide_number=slide.slide_number,
                        chunk_index=chunk_idx,
                        text=chunk_text,
                        char_start=start,
                        char_end=end,
                    )
                )
                chunk_idx += 1

            if end >= text_len:
                break

            next_start = max(end - chunk_overlap, start + 1)
            # Align overlap start cleanly to a word boundary when possible.
            if next_start > 0 and next_start < text_len and not text[next_start - 1].isspace():
                ws = text.find(" ", next_start, end)
                if ws != -1 and ws + 1 < end:
                    next_start = ws + 1
            start = next_start

    return chunks


def _find_natural_break(text: str, start: int, end: int) -> int:
    """Find a clean break position before `end`, staying reasonably close to `end`."""
    min_break = start + int((end - start) * 0.5)
    for sep in ("\n", ". ", "; ", " "):
        pos = text.rfind(sep, min_break, end)
        if pos != -1:
            return pos + (1 if sep == "\n" else len(sep))
    return end

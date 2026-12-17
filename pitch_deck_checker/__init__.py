"""Pitch Deck Number Checker package."""

import os

# Prevent macOS OpenMP runtime conflicts between PyTorch and faiss-cpu.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pitch_deck_checker.models import (
    Chunk,
    DeckAnalysisReport,
    ExtractedNumber,
    Inconsistency,
    MetricCategory,
)

__all__ = [
    "Chunk",
    "DeckAnalysisReport",
    "ExtractedNumber",
    "Inconsistency",
    "MetricCategory",
]

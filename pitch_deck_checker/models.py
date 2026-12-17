"""Pydantic data models for Pitch Deck Number Checker."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class MetricCategory(str, Enum):
    """Supported startup pitch deck metric categories."""

    REVENUE = "revenue"
    USERS = "users"
    MARKET_SIZE = "market_size"
    FUNDING_ASK = "funding_ask"


class SlideText(BaseModel):
    """Extracted text content for a single PDF slide/page."""

    slide_number: int = Field(..., ge=1)
    text: str


class Chunk(BaseModel):
    """A text chunk derived from a specific slide."""

    chunk_id: str
    slide_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    text: str
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)


class RetrievedChunk(BaseModel):
    """A chunk retrieved from FAISS with its similarity score."""

    chunk: Chunk
    score: float


class ExtractedNumber(BaseModel):
    """A structured numeric metric extracted from a pitch deck chunk."""

    category: MetricCategory
    sub_metric: str
    raw_text: str
    numeric_text: str
    value: float
    annualized_value: Optional[float] = None
    unit: str = ""
    timeframe: Optional[str] = None
    is_projected: bool = False
    slide_number: int = Field(..., ge=1)
    chunk_id: str
    faiss_score: float = 0.0
    context: str


class Inconsistency(BaseModel):
    """A flagged inconsistency across slides or between related metrics."""

    category: MetricCategory
    sub_metric: str
    severity: Literal["high", "medium", "low"]
    issue_type: str
    message: str
    slides: list[int]
    values: list[ExtractedNumber]


class DeckAnalysisReport(BaseModel):
    """Full analysis output for a pitch deck PDF."""

    filename: str
    total_slides: int
    total_chunks: int
    embedding_model: str
    faiss_index_size: int
    key_numbers: dict[MetricCategory, list[ExtractedNumber]]
    inconsistencies: list[Inconsistency]
    summary: dict[str, int]

"""Semantic retrieval + context-aware extraction of key startup metrics."""

from __future__ import annotations

import re
from typing import Iterable

from pitch_deck_checker.models import ExtractedNumber, MetricCategory, RetrievedChunk
from pitch_deck_checker.vector_store import FaissChunkStore

CATEGORY_QUERIES: dict[MetricCategory, list[str]] = {
    MetricCategory.REVENUE: [
        "annual recurring revenue ARR monthly recurring revenue MRR revenue sales",
        "financial traction revenue run rate revenue forecast",
    ],
    MetricCategory.USERS: [
        "total users active users MAU DAU WAU customers subscribers",
        "user growth adoption customer count traction",
    ],
    MetricCategory.MARKET_SIZE: [
        "market size TAM SAM SOM total addressable market serviceable market",
        "market opportunity industry size billion",
    ],
    MetricCategory.FUNDING_ASK: [
        "funding ask raising seed series A investment round capital",
        "use of funds target raise seeking investment",
    ],
}

_SCALE_MAP: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "m": 1_000_000.0,
    "mm": 1_000_000.0,
    "mn": 1_000_000.0,
    "million": 1_000_000.0,
    "b": 1_000_000_000.0,
    "bn": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
    "t": 1_000_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
}

_CURRENCY_MAP: dict[str, str] = {
    "$": "USD",
    "usd": "USD",
    "us$": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}

_CURRENCY_NUMBER_RE = re.compile(
    r"(?P<prefix>US\$|\$|€|£|USD|EUR|GBP)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>trillion|billion|million|thousand|mm|mn|bn|k|m|b|t)?\b"
    r"(?!\s*%)",
    re.IGNORECASE,
)

_COUNT_NUMBER_RE = re.compile(
    r"(?<![$€£\d.,])"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>trillion|billion|million|thousand|mm|mn|bn|k|m|b)?\b"
    r"\+?"
    r"(?!\s*%)",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(20[1-3]\d)\b")
_QUARTER_RE = re.compile(r"\b(Q[1-4]\s*20[1-3]\d|Q[1-4])\b", re.IGNORECASE)
_PROJECTION_RE = re.compile(
    r"\b(projected|projection|forecast|target|targeting|expected|est\.?|estimated|plan|goal|by\s+20[2-3]\d|202[7-9]|203\d)\b",
    re.IGNORECASE,
)

# Clause/cue patterns for each category
_REVENUE_CUE_RE = re.compile(
    r"\b(arr|mrr|annual\s+recurring\s+revenue|monthly\s+recurring\s+revenue|run[\s-]?rate|revenue|sales|gmv)\b",
    re.IGNORECASE,
)
_REVENUE_EXCLUDE_RE = re.compile(
    r"\b(valuation|cap|pre-money|post-money|cac|ltv|acv|arpu|burn|funding|raise|raising|ask|tam|sam|som|market)\b",
    re.IGNORECASE,
)

_USER_CUE_RE = re.compile(
    r"\b(mau|dau|wau|monthly\s+active\s+users?|daily\s+active\s+users?|weekly\s+active\s+users?|active\s+users?|total\s+users?|registered\s+users?|users?|paying\s+customers?|enterprise\s+customers?|customers?|subscribers?|accounts?|members?)\b",
    re.IGNORECASE,
)
_USER_EXCLUDE_RE = re.compile(
    r"\b(tam|sam|som|revenue|arr|mrr|funding|raise|raising|valuation|cac|ltv)\b",
    re.IGNORECASE,
)

_MARKET_CUE_RE = re.compile(
    r"\b(tam|sam|som|total\s+addressable\s+market|serviceable\s+addressable\s+market|serviceable\s+obtainable\s+market|addressable\s+market|market\s+size|market\s+opportunity|global\s+market|industry\s+size)\b",
    re.IGNORECASE,
)

_FUNDING_CUE_RE = re.compile(
    r"\b(funding\s+ask|the\s+ask|ask|raising|raise|target\s+raise|seeking|seed\s+round|pre-seed|series\s+[a-d]|round\s+size|capital\s+raise)\b",
    re.IGNORECASE,
)
_VALUATION_NEAR_RE = re.compile(
    r"\b(pre-?money|post-?money|valuation|cap)\b",
    re.IGNORECASE,
)


def _parse_numeric_match(match: re.Match[str], require_currency: bool = False) -> tuple[float, str, str] | None:
    prefix = (match.group("prefix") or "").strip() if "prefix" in match.re.groupindex else ""
    num_str = match.group("num")
    scale_str = (match.group("scale") or "").strip().lower()

    if require_currency and not prefix:
        return None

    try:
        base_val = float(num_str.replace(",", ""))
    except ValueError:
        return None

    # Ignore bare 4-digit years like 2024, 2025, 2026 when unscaled and without currency
    if not prefix and not scale_str and 1990 <= base_val <= 2040 and "." not in num_str and "," not in num_str:
        return None

    multiplier = _SCALE_MAP.get(scale_str, 1.0)
    value = base_val * multiplier
    unit = _CURRENCY_MAP.get(prefix.lower(), "USD" if prefix else "")
    numeric_text = match.group(0).strip()
    return value, unit, numeric_text


def _split_clauses(chunk_text: str) -> list[str]:
    """Split a chunk into fine-grained lines/clauses while preserving labels."""
    clauses: list[str] = []
    for line in chunk_text.splitlines():
        parts = re.split(r"\s*\|\s*|\s*;\s*|\s+•\s+", line)
        for part in parts:
            cleaned = part.strip(" -•\t")
            if cleaned:
                clauses.append(cleaned)
    return clauses


def _extract_timeframe(text: str) -> tuple[str | None, bool]:
    is_projected = bool(_PROJECTION_RE.search(text))
    q_match = _QUARTER_RE.search(text)
    if q_match:
        return q_match.group(1).upper().replace("  ", " "), is_projected
    y_match = _YEAR_RE.search(text)
    if y_match:
        return y_match.group(1), is_projected
    if is_projected:
        return "projected", True
    return None, False


def _detect_revenue_sub_metric(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(mrr|monthly\s+recurring\s+revenue)\b", low):
        return "mrr"
    if re.search(r"\b(arr|annual\s+recurring\s+revenue)\b", low):
        return "arr"
    if re.search(r"\brun[\s-]?rate\b", low):
        return "run_rate"
    if re.search(r"\bgmv\b", low):
        return "gmv"
    return "revenue"


def _detect_user_sub_metric(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(dau|daily\s+active\s+users?)\b", low):
        return "dau"
    if re.search(r"\b(wau|weekly\s+active\s+users?)\b", low):
        return "wau"
    if re.search(r"\b(mau|monthly\s+active\s+users?)\b", low):
        return "mau"
    if re.search(r"\b(paying\s+customers?|paid\s+customers?|enterprise\s+customers?|customers?)\b", low):
        return "paying_customers"
    if re.search(r"\bactive\s+users?\b", low):
        return "active_users"
    return "total_users"


def _detect_market_sub_metric(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(tam|total\s+addressable\s+market)\b", low):
        return "tam"
    if re.search(r"\b(sam|serviceable\s+addressable\s+market)\b", low):
        return "sam"
    if re.search(r"\b(som|serviceable\s+obtainable\s+market)\b", low):
        return "som"
    return "market_size"


def _is_valuation_number(clause: str, match_start: int, match_end: int) -> bool:
    """Check whether a currency match in a funding clause actually describes valuation/cap."""
    after = clause[match_end : match_end + 30]
    before = clause[max(0, match_start - 25) : match_start]
    if re.search(r"^\s*(pre-?money|post-?money|valuation|cap)\b", after, re.IGNORECASE):
        return True
    if re.search(r"\b(at\s+(?:a\s+)?|valuation\s*(?:of|:)?\s*|cap\s*(?:of|:)?\s*)$", before, re.IGNORECASE):
        return True
    return False


def _extract_from_clause(
    clause: str,
    category: MetricCategory,
    slide_number: int,
    chunk_id: str,
    faiss_score: float,
) -> list[ExtractedNumber]:
    results: list[ExtractedNumber] = []
    timeframe, is_projected = _extract_timeframe(clause)

    if category == MetricCategory.REVENUE:
        if not _REVENUE_CUE_RE.search(clause):
            return results
        rev_segments = re.split(
            r",\s+(?=(?:[$€£]|USD|EUR|GBP))|\s+(?:with|and|vs\.?)\s+(?=(?:[$€£]|USD|EUR|GBP))",
            clause,
            flags=re.IGNORECASE,
        )
        for seg in rev_segments:
            seg = seg.strip()
            if not seg:
                continue
            seg_has_cue = bool(_REVENUE_CUE_RE.search(seg))
            if not seg_has_cue and len(rev_segments) == 1:
                continue
            sub_metric = _detect_revenue_sub_metric(seg if seg_has_cue else clause)
            for m in _CURRENCY_NUMBER_RE.finditer(seg):
                parsed = _parse_numeric_match(m, require_currency=True)
                if not parsed:
                    continue
                value, unit, numeric_text = parsed
                # Check local window around the number so we don't grab an unrelated CAC/valuation on same line
                local_window = seg[max(0, m.start() - 35) : min(len(seg), m.end() + 35)]
                if _REVENUE_EXCLUDE_RE.search(local_window) and not _REVENUE_CUE_RE.search(local_window):
                    continue
                if not seg_has_cue and not _REVENUE_CUE_RE.search(local_window):
                    continue
                local_sub = _detect_revenue_sub_metric(local_window)
                effective_sub = local_sub if local_sub != "revenue" else sub_metric
                annualized = value * 12.0 if effective_sub == "mrr" else (value if effective_sub in {"arr", "run_rate"} else None)
                results.append(
                    ExtractedNumber(
                        category=MetricCategory.REVENUE,
                        sub_metric=effective_sub,
                        raw_text=seg,
                        numeric_text=numeric_text,
                        value=value,
                        annualized_value=annualized,
                        unit=unit,
                        timeframe=timeframe,
                        is_projected=is_projected,
                        slide_number=slide_number,
                        chunk_id=chunk_id,
                        faiss_score=faiss_score,
                        context=clause,
                    )
                )

    elif category == MetricCategory.MARKET_SIZE:
        if not _MARKET_CUE_RE.search(clause):
            return results
        # Split further on commas if multiple TAM/SAM/SOM items are in one sentence
        segments = re.split(r",\s*(?=(?:TAM|SAM|SOM|Total\s+Addressable|Serviceable)\b)", clause, flags=re.IGNORECASE)
        for seg in segments:
            if not _MARKET_CUE_RE.search(seg):
                continue
            sub_metric = _detect_market_sub_metric(seg)
            for m in _CURRENCY_NUMBER_RE.finditer(seg):
                parsed = _parse_numeric_match(m, require_currency=True)
                if not parsed:
                    continue
                value, unit, numeric_text = parsed
                # Market sizes are normally >= $1M; ignore tiny numbers like "$5/user"
                if value < 100_000:
                    continue
                results.append(
                    ExtractedNumber(
                        category=MetricCategory.MARKET_SIZE,
                        sub_metric=sub_metric,
                        raw_text=seg.strip(),
                        numeric_text=numeric_text,
                        value=value,
                        unit=unit,
                        timeframe=timeframe,
                        is_projected=is_projected,
                        slide_number=slide_number,
                        chunk_id=chunk_id,
                        faiss_score=faiss_score,
                        context=clause,
                    )
                )

    elif category == MetricCategory.FUNDING_ASK:
        if not _FUNDING_CUE_RE.search(clause):
            return results
        for m in _CURRENCY_NUMBER_RE.finditer(clause):
            parsed = _parse_numeric_match(m, require_currency=True)
            if not parsed:
                continue
            if _is_valuation_number(clause, m.start(), m.end()):
                continue
            value, unit, numeric_text = parsed
            if value < 10_000:
                continue
            results.append(
                ExtractedNumber(
                    category=MetricCategory.FUNDING_ASK,
                    sub_metric="funding_ask",
                    raw_text=clause,
                    numeric_text=numeric_text,
                    value=value,
                    unit=unit,
                    timeframe=timeframe,
                    is_projected=is_projected,
                    slide_number=slide_number,
                    chunk_id=chunk_id,
                    faiss_score=faiss_score,
                    context=clause,
                )
            )

    elif category == MetricCategory.USERS:
        if not _USER_CUE_RE.search(clause):
            return results
        # Split comma/conjunction-separated user stats like "120,000 active users across 4,200 paying customers"
        segments = re.split(
            r",\s+(?=\d)|\s+(?:and|across|with)\s+(?=\d)",
            clause,
            flags=re.IGNORECASE,
        )
        for seg in segments:
            seg = seg.strip()
            if not seg or not _USER_CUE_RE.search(seg):
                continue
            for m in _COUNT_NUMBER_RE.finditer(seg):
                # Skip numbers inside currency expressions
                if m.start() > 0 and seg[m.start() - 1] in "$€£":
                    continue
                parsed = _parse_numeric_match(m, require_currency=False)
                if not parsed:
                    continue
                value, _, numeric_text = parsed
                local_window = seg[max(0, m.start() - 25) : min(len(seg), m.end() + 35)]
                if _USER_EXCLUDE_RE.search(local_window) and not _USER_CUE_RE.search(local_window):
                    continue
                # Must have a user cue close by
                if not _USER_CUE_RE.search(local_window):
                    continue
                # Prefer label immediately following the number (e.g. "85,000 active users") over leading prefix
                after_window = seg[m.end() : min(len(seg), m.end() + 35)]
                sub_metric = (
                    _detect_user_sub_metric(after_window)
                    if _USER_CUE_RE.search(after_window)
                    else _detect_user_sub_metric(seg)
                )
                # Ignore tiny single-digit numbers unless scaled (like "5M users") or paying enterprise customers
                if value < 10 and sub_metric != "paying_customers":
                    continue
                results.append(
                    ExtractedNumber(
                        category=MetricCategory.USERS,
                        sub_metric=sub_metric,
                        raw_text=seg,
                        numeric_text=numeric_text,
                        value=value,
                        unit="users" if sub_metric != "paying_customers" else "customers",
                        timeframe=timeframe,
                        is_projected=is_projected,
                        slide_number=slide_number,
                        chunk_id=chunk_id,
                        faiss_score=faiss_score,
                        context=clause,
                    )
                )

    return results


def _deduplicate_extracted(items: Iterable[ExtractedNumber]) -> list[ExtractedNumber]:
    """Deduplicate identical numbers extracted from overlapping chunks on the same slide."""
    best: dict[tuple[int, MetricCategory, str, float, str | None, bool], ExtractedNumber] = {}
    for item in items:
        key = (
            item.slide_number,
            item.category,
            item.sub_metric,
            round(item.value, 4),
            item.timeframe,
            item.is_projected,
        )
        if key not in best or item.faiss_score > best[key].faiss_score:
            best[key] = item
    return sorted(best.values(), key=lambda x: (x.slide_number, x.sub_metric, -x.faiss_score))


def extract_key_numbers(
    store: FaissChunkStore,
    top_k_per_query: int | None = None,
    min_faiss_score: float = 0.05,
) -> dict[MetricCategory, list[ExtractedNumber]]:
    """Query FAISS for each key metric category and extract structured numbers."""
    total_chunks = store.size
    if top_k_per_query is None:
        top_k_per_query = max(12, total_chunks)

    extracted: dict[MetricCategory, list[ExtractedNumber]] = {
        cat: [] for cat in MetricCategory
    }

    for category, queries in CATEGORY_QUERIES.items():
        retrieved: list[RetrievedChunk] = store.search_multi(
            queries=queries,
            top_k_per_query=top_k_per_query,
        )
        candidates: list[ExtractedNumber] = []
        for item in retrieved:
            if item.score < min_faiss_score:
                continue
            for clause in _split_clauses(item.chunk.text):
                candidates.extend(
                    _extract_from_clause(
                        clause=clause,
                        category=category,
                        slide_number=item.chunk.slide_number,
                        chunk_id=item.chunk.chunk_id,
                        faiss_score=round(item.score, 4),
                    )
                )
        extracted[category] = _deduplicate_extracted(candidates)

    return extracted

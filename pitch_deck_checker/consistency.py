"""Cross-slide and logical consistency checks for extracted pitch deck numbers."""

from __future__ import annotations

import re
from collections import defaultdict

from pitch_deck_checker.models import ExtractedNumber, Inconsistency, MetricCategory


def _format_value(val: float, unit: str) -> str:
    prefix = "$" if unit == "USD" else ("€" if unit == "EUR" else ("£" if unit == "GBP" else ""))
    suffix = f" {unit}" if unit and not prefix else ""
    if val >= 1_000_000_000:
        return f"{prefix}{val / 1_000_000_000:.2f}B{suffix}".rstrip()
    if val >= 1_000_000:
        return f"{prefix}{val / 1_000_000:.2f}M{suffix}".rstrip()
    if val >= 1_000:
        return f"{prefix}{val / 1_000:.1f}K{suffix}".rstrip()
    return f"{prefix}{val:,.0f}{suffix}".rstrip()


def _extract_year(timeframe: str | None) -> str | None:
    if not timeframe:
        return None
    m = re.search(r"20[1-3]\d", timeframe)
    return m.group(0) if m else None


def _timeframes_compatible(a: ExtractedNumber, b: ExtractedNumber) -> bool:
    """Return True if two metrics describe the same period/status and should match."""
    if a.is_projected != b.is_projected:
        return False
    year_a = _extract_year(a.timeframe)
    year_b = _extract_year(b.timeframe)
    if year_a and year_b and year_a != year_b:
        return False
    # Different quarters in same year (e.g. Q1 vs Q4) shouldn't be compared as contradictory
    q_a = re.search(r"Q[1-4]", a.timeframe or "", re.IGNORECASE)
    q_b = re.search(r"Q[1-4]", b.timeframe or "", re.IGNORECASE)
    if q_a and q_b and q_a.group(0).upper() != q_b.group(0).upper():
        return False
    return True


def _relative_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b))
    if denom == 0:
        return 0.0
    return abs(a - b) / denom


def _cluster_compatible_items(items: list[ExtractedNumber]) -> list[list[ExtractedNumber]]:
    """Group items that are mutually timeframe-compatible for cross-slide comparison."""
    groups: list[list[ExtractedNumber]] = []
    for item in items:
        placed = False
        for group in groups:
            if all(_timeframes_compatible(item, member) for member in group):
                group.append(item)
                placed = True
                break
        if not placed:
            groups.append([item])
    return groups


def _check_cross_slide_mismatches(
    key_numbers: dict[MetricCategory, list[ExtractedNumber]],
    rel_tolerance: float = 0.02,
) -> list[Inconsistency]:
    issues: list[Inconsistency] = []

    for category, items in key_numbers.items():
        by_sub: dict[str, list[ExtractedNumber]] = defaultdict(list)
        for item in items:
            by_sub[item.sub_metric].append(item)

        for sub_metric, sub_items in by_sub.items():
            for group in _cluster_compatible_items(sub_items):
                if len(group) < 2:
                    continue
                values = [x.value for x in group]
                min_v, max_v = min(values), max(values)
                diff = _relative_diff(min_v, max_v)
                if diff <= rel_tolerance:
                    continue

                slides = sorted({x.slide_number for x in group})
                severity = "high" if diff > 0.10 else "medium"
                formatted = ", ".join(
                    f"Slide {x.slide_number}: {x.numeric_text} ({_format_value(x.value, x.unit)})"
                    for x in sorted(group, key=lambda i: i.slide_number)
                )
                label = sub_metric.upper() if sub_metric in {"arr", "mrr", "tam", "sam", "som", "mau", "dau", "wau", "gmv"} else sub_metric.replace("_", " ").title()
                issues.append(
                    Inconsistency(
                        category=category,
                        sub_metric=sub_metric,
                        severity=severity,
                        issue_type="cross_slide_mismatch",
                        message=(
                            f"Conflicting {label} figures across slides "
                            f"({diff * 100:.1f}% discrepancy): {formatted}."
                        ),
                        slides=slides,
                        values=sorted(group, key=lambda i: i.slide_number),
                    )
                )

    return issues


def _check_arr_mrr_consistency(
    revenue_items: list[ExtractedNumber],
    rel_tolerance: float = 0.05,
) -> list[Inconsistency]:
    """Check whether ARR and annualized MRR (MRR * 12) match when both appear."""
    issues: list[Inconsistency] = []
    arr_items = [x for x in revenue_items if x.sub_metric == "arr"]
    mrr_items = [x for x in revenue_items if x.sub_metric == "mrr"]

    arr_groups = _cluster_compatible_items(arr_items)
    mrr_groups = _cluster_compatible_items(mrr_items)
    seen_pairs: set[tuple[float, float]] = set()

    for a_group in arr_groups:
        for m_group in mrr_groups:
            if not _timeframes_compatible(a_group[0], m_group[0]):
                continue
            # Group by distinct ARR / MRR amounts to avoid redundant per-slide warnings
            by_arr_val: dict[float, list[ExtractedNumber]] = defaultdict(list)
            for a in a_group:
                by_arr_val[round(a.value, 2)].append(a)
            by_mrr_val: dict[float, list[ExtractedNumber]] = defaultdict(list)
            for m in m_group:
                by_mrr_val[round(m.value, 2)].append(m)

            for arr_val, arr_list in by_arr_val.items():
                for mrr_val, mrr_list in by_mrr_val.items():
                    if (arr_val, mrr_val) in seen_pairs:
                        continue
                    annualized_mrr = mrr_val * 12.0
                    diff = _relative_diff(arr_val, annualized_mrr)
                    if diff > rel_tolerance:
                        seen_pairs.add((arr_val, mrr_val))
                        arr_slides = sorted({x.slide_number for x in arr_list})
                        mrr_slides = sorted({x.slide_number for x in mrr_list})
                        slides = sorted(set(arr_slides) | set(mrr_slides))
                        arr_label = "Slide " + ", ".join(str(s) for s in arr_slides) if len(arr_slides) == 1 else "Slides " + ", ".join(str(s) for s in arr_slides)
                        mrr_label = "Slide " + ", ".join(str(s) for s in mrr_slides) if len(mrr_slides) == 1 else "Slides " + ", ".join(str(s) for s in mrr_slides)
                        rep_arr = arr_list[0]
                        rep_mrr = mrr_list[0]
                        issues.append(
                            Inconsistency(
                                category=MetricCategory.REVENUE,
                                sub_metric="arr_vs_mrr",
                                severity="high",
                                issue_type="arr_mrr_mismatch",
                                message=(
                                    f"ARR vs MRR mismatch ({diff * 100:.1f}% discrepancy): "
                                    f"{arr_label} states {rep_arr.numeric_text} ARR "
                                    f"({_format_value(rep_arr.value, rep_arr.unit)}), whereas {mrr_label} "
                                    f"states {rep_mrr.numeric_text} MRR (annualizes to {_format_value(annualized_mrr, rep_mrr.unit)})."
                                ),
                                slides=slides,
                                values=[*arr_list, *mrr_list],
                            )
                        )
    return issues


def _check_market_hierarchy(market_items: list[ExtractedNumber]) -> list[Inconsistency]:
    """Ensure TAM >= SAM >= SOM when multiple tiers are reported."""
    issues: list[Inconsistency] = []
    by_tier: dict[str, list[ExtractedNumber]] = defaultdict(list)
    for item in market_items:
        if item.sub_metric in {"tam", "sam", "som"}:
            by_tier[item.sub_metric].append(item)

    pairs = [("tam", "sam"), ("sam", "som"), ("tam", "som")]
    for larger_key, smaller_key in pairs:
        for larger in by_tier.get(larger_key, []):
            for smaller in by_tier.get(smaller_key, []):
                if not _timeframes_compatible(larger, smaller):
                    continue
                if smaller.value > larger.value:
                    issues.append(
                        Inconsistency(
                            category=MetricCategory.MARKET_SIZE,
                            sub_metric=f"{larger_key}_vs_{smaller_key}",
                            severity="high",
                            issue_type="logical_contradiction",
                            message=(
                                f"Market hierarchy contradiction: {smaller_key.upper()} "
                                f"({smaller.numeric_text} on Slide {smaller.slide_number}) "
                                f"exceeds {larger_key.upper()} "
                                f"({larger.numeric_text} on Slide {larger.slide_number})."
                            ),
                            slides=sorted({larger.slide_number, smaller.slide_number}),
                            values=[larger, smaller],
                        )
                    )
    return issues


def _check_user_hierarchy(user_items: list[ExtractedNumber]) -> list[Inconsistency]:
    """Ensure total_users >= active_users >= mau >= wau >= dau and total_users >= paying_customers."""
    issues: list[Inconsistency] = []
    by_sub: dict[str, list[ExtractedNumber]] = defaultdict(list)
    for item in user_items:
        by_sub[item.sub_metric].append(item)

    pairs = [
        ("total_users", "active_users"),
        ("total_users", "mau"),
        ("total_users", "dau"),
        ("total_users", "paying_customers"),
        ("active_users", "dau"),
        ("mau", "wau"),
        ("mau", "dau"),
        ("wau", "dau"),
    ]
    for larger_key, smaller_key in pairs:
        for larger in by_sub.get(larger_key, []):
            for smaller in by_sub.get(smaller_key, []):
                if not _timeframes_compatible(larger, smaller):
                    continue
                if smaller.value > larger.value:
                    issues.append(
                        Inconsistency(
                            category=MetricCategory.USERS,
                            sub_metric=f"{larger_key}_vs_{smaller_key}",
                            severity="high",
                            issue_type="logical_contradiction",
                            message=(
                                f"User metric contradiction: {smaller_key.replace('_', ' ')} "
                                f"({smaller.numeric_text} on Slide {smaller.slide_number}) "
                                f"exceeds {larger_key.replace('_', ' ')} "
                                f"({larger.numeric_text} on Slide {larger.slide_number})."
                            ),
                            slides=sorted({larger.slide_number, smaller.slide_number}),
                            values=[larger, smaller],
                        )
                    )
    return issues


def detect_inconsistencies(
    key_numbers: dict[MetricCategory, list[ExtractedNumber]],
) -> list[Inconsistency]:
    """Run all cross-slide and logical consistency checks across extracted numbers."""
    issues: list[Inconsistency] = []
    issues.extend(_check_cross_slide_mismatches(key_numbers))
    issues.extend(_check_arr_mrr_consistency(key_numbers.get(MetricCategory.REVENUE, [])))
    issues.extend(_check_market_hierarchy(key_numbers.get(MetricCategory.MARKET_SIZE, [])))
    issues.extend(_check_user_hierarchy(key_numbers.get(MetricCategory.USERS, [])))
    return issues

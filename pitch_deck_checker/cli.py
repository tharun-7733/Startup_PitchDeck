"""Command-line interface for Pitch Deck Number Checker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pitch_deck_checker.checker import analyze_pitch_deck
from pitch_deck_checker.models import DeckAnalysisReport, MetricCategory


def render_report(report: DeckAnalysisReport, console: Console) -> None:
    """Pretty-print a pitch deck analysis report to the terminal."""
    console.print(
        Panel.fit(
            f"[bold]{report.filename}[/bold]\n"
            f"Slides: {report.total_slides} | Chunks: {report.total_chunks} | "
            f"FAISS vectors: {report.faiss_index_size}\n"
            f"Model: {report.embedding_model}",
            title="Pitch Deck Number Checker",
        )
    )

    table = Table(title="Extracted Key Numbers", show_lines=True)
    table.add_column("Category", style="cyan", no_wrap=True)
    table.add_column("Sub-metric", style="magenta")
    table.add_column("Slide", justify="right", style="green")
    table.add_column("Value", style="bold")
    table.add_column("Timeframe")
    table.add_column("FAISS Score", justify="right")
    table.add_column("Context")

    for category in MetricCategory:
        for item in report.key_numbers.get(category, []):
            tf = item.timeframe or ("projected" if item.is_projected else "current")
            table.add_row(
                category.value,
                item.sub_metric,
                str(item.slide_number),
                item.numeric_text,
                tf,
                f"{item.faiss_score:.3f}",
                item.context[:85] + ("..." if len(item.context) > 85 else ""),
            )
    console.print(table)

    if not report.inconsistencies:
        console.print("[bold green]No cross-slide numeric inconsistencies detected.[/bold green]")
        return

    console.print(
        f"\n[bold red]Flagged Inconsistencies ({len(report.inconsistencies)}):[/bold red]"
    )
    for idx, issue in enumerate(report.inconsistencies, start=1):
        color = "red" if issue.severity == "high" else "yellow"
        slides_str = ", ".join(str(s) for s in issue.slides)
        console.print(
            f"  {idx}. [{color}][{issue.severity.upper()}][/{color}] "
            f"({issue.category.value} / {issue.issue_type}, slides {slides_str}): {issue.message}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract key numbers from a pitch deck PDF and flag inconsistencies."
    )
    parser.add_argument("pdf_path", type=Path, help="Path to the startup pitch deck PDF")
    parser.add_argument("--json", action="store_true", help="Output raw JSON report")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    args = parser.parse_args()

    report, _ = analyze_pitch_deck(
        source=args.pdf_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if args.json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        render_report(report, Console())


if __name__ == "__main__":
    main()

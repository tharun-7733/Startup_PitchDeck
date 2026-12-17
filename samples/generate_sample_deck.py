"""Generate realistic startup pitch deck PDFs for testing and demonstration."""

from __future__ import annotations

from pathlib import Path

import pymupdf


def _build_pdf(slides: list[tuple[str, list[str]]], out_path: Path) -> None:
    doc = pymupdf.open()
    for idx, (title, bullets) in enumerate(slides, start=1):
        page = doc.new_page(width=960, height=540)
        page.insert_text((50, 60), f"Slide {idx}: {title}", fontsize=22, fontname="helv")
        y = 115
        for bullet in bullets:
            page.insert_text((60, y), f"- {bullet}", fontsize=13, fontname="helv")
            y += 32
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    doc.close()


def generate_samples(out_dir: Path | None = None) -> tuple[Path, Path]:
    target_dir = out_dir or Path(__file__).resolve().parent

    inconsistent_slides = [
        (
            "CloudPulse AI - Executive Summary",
            [
                "Automated cloud cost optimization and Kubernetes observability.",
                "Traction snapshot: $1.8M ARR | 145,000 active users | 4,200 paying customers.",
                "Raising $3.5M Seed round to accelerate enterprise go-to-market.",
            ],
        ),
        (
            "The Problem",
            [
                "Engineering teams waste 32% of cloud spend due to idle GPU and cluster capacity.",
                "Manual tagging and static alerts miss 80% of runtime cost anomalies.",
            ],
        ),
        (
            "The Solution",
            [
                "Zero-touch eBPF telemetry agent deployed in under 5 minutes.",
                "Delivers 99.95% uptime SLA with automated rightsizing recommendations.",
            ],
        ),
        (
            "Market Opportunity",
            [
                "TAM: $48B global cloud infrastructure & FinOps software market.",
                "SAM: $11.5B mid-market and enterprise Kubernetes environments.",
                "SOM: $1.2B initial wedge across North American SaaS companies.",
            ],
        ),
        (
            "Traction & Key Metrics",
            [
                "Current ARR: $1.8M (up 210% YoY).",
                "Monthly Recurring Revenue (MRR): $185K as of Q4.",
                "120,000 active users across 4,200 paying customers.",
                "Net dollar retention of 128% across annual contracts.",
            ],
        ),
        (
            "Business Model & Unit Economics",
            [
                "Tiered SaaS subscription: $49/seat/month plus usage-based cluster pricing.",
                "Average Contract Value (ACV): $14K | LTV: $42K | CAC: $3.2K.",
            ],
        ),
        (
            "Market Expansion & Competition",
            [
                "Expanding into multi-cloud AI workload scheduling.",
                "Competing in a $54B Total Addressable Market (TAM) growing at 22% CAGR.",
            ],
        ),
        (
            "Financial Projections",
            [
                "2024 Actual Revenue: $750K.",
                "2025 ARR: $1.8M.",
                "2026 Projected Revenue: $5.4M.",
                "2027 Forecast Revenue: $14.0M.",
            ],
        ),
        (
            "Team & Roadmap",
            [
                "Founded by former infrastructure leads from Datadog and HashiCorp.",
                "2026 Target: scale to 350,000 projected active users.",
            ],
        ),
        (
            "The Ask & Use of Funds",
            [
                "Seeking $4.0M Seed round at an $18M pre-money valuation.",
                "Allocation: 50% Engineering, 35% Sales & Marketing, 15% Operations.",
            ],
        ),
    ]

    consistent_slides = [
        (
            "MetricFlow - Executive Summary",
            [
                "Real-time revenue analytics for B2B marketplaces.",
                "Current traction: $2.4M ARR | 85,000 active users | 1,600 paying customers.",
                "Raising $5.0M Seed round.",
            ],
        ),
        (
            "Market Size",
            [
                "Total Addressable Market (TAM): $36B.",
                "Serviceable Addressable Market (SAM): $9.0B.",
                "Serviceable Obtainable Market (SOM): $900M.",
            ],
        ),
        (
            "Traction Details",
            [
                "ARR: $2.4M with $200K MRR.",
                "Total users: 150,000 registered users and 85,000 active users.",
                "1,600 paying customers globally.",
            ],
        ),
        (
            "Financials & The Ask",
            [
                "2024 Revenue: $900K | 2026 Projected Revenue: $6.5M.",
                "TAM remains $36B across global commerce analytics.",
                "Funding ask: $5.0M Seed at $22M pre-money valuation.",
            ],
        ),
    ]

    inconsistent_path = target_dir / "sample_pitch_deck.pdf"
    consistent_path = target_dir / "consistent_pitch_deck.pdf"
    _build_pdf(inconsistent_slides, inconsistent_path)
    _build_pdf(consistent_slides, consistent_path)
    return inconsistent_path, consistent_path


if __name__ == "__main__":
    p1, p2 = generate_samples()
    print(f"Generated:\n- {p1}\n- {p2}")

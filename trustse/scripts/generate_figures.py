#!/usr/bin/env python3
"""
scripts/generate_figures.py
-----------------------------
Loads the most recent RQ1–RQ3 result files and regenerates all
paper figures (PDFs and PNGs) in the figures/ directory.

Usage:
  python scripts/generate_figures.py
  python scripts/generate_figures.py --rq1 results/rq1/rq1_results_123.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from trustse.config import RESULTS_DIR, FIGURES_DIR
from trustse.evaluation.visualization import (
    generate_all_figures,
    plot_trustscore_radar,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("generate_figures")


def _load_latest(subdir: str) -> dict:
    """Load the most recent results JSON from a results subdirectory."""
    results_dir = RESULTS_DIR / subdir
    if not results_dir.exists():
        return {}
    files = sorted(results_dir.glob("*.json"), key=lambda f: f.stat().st_mtime)
    if not files:
        return {}
    path = files[-1]
    logger.info(f"Loading {path}")
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Generate TrustSE paper figures")
    parser.add_argument("--rq1", default=None)
    parser.add_argument("--rq2", default=None)
    parser.add_argument("--rq3", default=None)
    args = parser.parse_args()

    rq1 = json.load(open(args.rq1)) if args.rq1 else _load_latest("rq1")
    rq2 = json.load(open(args.rq2)) if args.rq2 else _load_latest("rq2")
    rq3 = json.load(open(args.rq3)) if args.rq3 else _load_latest("rq3")

    if not any([rq1, rq2, rq3]):
        logger.warning("No results found — run experiments first.")
        logger.info("Generating demo figures with synthetic scores...")

    # Sample TrustScore for Fig 1 radar chart
    sample_ts = {
        "syntactic":   0.97,
        "semantic":    0.74,
        "api_validity": 0.61,
        "security":    0.88,
        "testability": 0.82,
        "behavioral":  0.79,
        "style":       0.66,
    }

    generate_all_figures(
        rq1_results=rq1 or None,
        rq2_results=rq2 or None,
        rq3_results=rq3 or None,
        sample_trustscore=sample_ts,
    )

    # List what was generated
    figs = list(FIGURES_DIR.glob("*.pdf"))
    logger.info(f"Generated {len(figs)} figures:")
    for f in sorted(figs):
        logger.info(f"  {f.name}")


if __name__ == "__main__":
    main()

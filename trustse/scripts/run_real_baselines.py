#!/usr/bin/env python3
"""
scripts/run_real_baselines.py
-------------------------------
Compute REAL baseline scores for TrustSE RQ1 comparison.

Runs three static analysis tools on each TRAB snippet and saves a CSV
that the RQ1Evaluator loads instead of generating synthetic scores:

  bandit_score     — Bandit security linter (B001-B612 rules)
                     Higher = more security issues = more defective
  pylint_score     — Pylint code quality (E+W+C+R messages)
                     Higher = more issues = more defective (inverted from Pylint's own 0-10 scale)
  cc_score         — Radon cyclomatic complexity (average per function)
                     Higher = more complex = more defective
  sonarqube_score  — Approximated as 0.40*bandit + 0.60*pylint
                     (SonarQube combines security + quality analysis)
  random_baseline  — U(0,1) noise, calibrated seed
  majority_baseline— Constant = defect_rate (always predicts majority class)

Each score is in [0,1] where HIGHER = more likely defective, consistent
with the RQ1Evaluator convention (lower TrustScore → more likely defective;
higher baseline score → more likely defective).

Usage:
  pip install bandit pylint radon
  python scripts/run_real_baselines.py \\
      --data data/trab/trab_test.json \\
      --output results/rq1/baselines.csv

Then re-run RQ1:
  python experiments/rq1_defect_prediction.py \\
      --data  data/trab/trab_test.json \\
      --baselines results/rq1/baselines.csv

Requirements: bandit >= 1.7, pylint >= 3.0, radon >= 6.0
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_real_baselines")

import numpy as np


# ── Tool availability check ────────────────────────────────────────────────

def check_tools() -> Dict[str, bool]:
    available = {}
    for tool in ("bandit", "pylint", "radon"):
        try:
            subprocess.run(
                [sys.executable, "-m", tool, "--version"],
                capture_output=True, timeout=10,
            )
            available[tool] = True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            available[tool] = False
    return available


# ── Per-snippet scoring functions ─────────────────────────────────────────

def score_bandit(code: str, snippet_id: str) -> float:
    """
    Run bandit security linter on a code snippet.

    Returns a defect-risk score in [0,1]:
      0.0 = no security issues detected
      1.0 = maximum security issue density

    Severity weights: HIGH=3.0, MEDIUM=1.5, LOW=0.5
    Score = min(1, sum_of_weighted_issues / (n_lines * 3.0))
    """
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(textwrap.dedent(code))
            fname = f.name

        result = subprocess.run(
            [sys.executable, "-m", "bandit", "-f", "json", "-q", "--silent", fname],
            capture_output=True, text=True, timeout=15,
        )
        os.unlink(fname)

        if not result.stdout.strip():
            return 0.0

        data = json.loads(result.stdout)
        issues = data.get("results", [])
        if not issues:
            return 0.0

        severity_map = {"HIGH": 3.0, "MEDIUM": 1.5, "LOW": 0.5}
        weighted_sum = sum(
            severity_map.get(issue.get("issue_severity", "LOW"), 0.5)
            for issue in issues
        )
        n_lines = max(1, len(code.splitlines()))
        return float(min(1.0, weighted_sum / (n_lines * 3.0)))

    except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError):
        return 0.0
    except Exception as exc:
        logger.debug("Bandit error on %s: %s", snippet_id, exc)
        return 0.0
    finally:
        try:
            if "fname" in locals():
                os.unlink(fname)
        except OSError:
            pass


def score_pylint(code: str, snippet_id: str) -> float:
    """
    Run Pylint on a code snippet.

    Pylint rates code 0–10 (10 = perfect). We invert to defect-risk:
      defect_score = 1 - (pylint_rating / 10)

    Uses only Error (E) and Warning (W) categories to reduce
    stylistic noise, consistent with SonarQube's issue taxonomy.
    """
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(textwrap.dedent(code))
            fname = f.name

        result = subprocess.run(
            [
                sys.executable, "-m", "pylint", fname,
                "--score=yes",
                "--disable=all",
                "--enable=E,W",       # errors and warnings only
                "--output-format=text",
                "--reports=no",
            ],
            capture_output=True, text=True, timeout=20,
        )
        os.unlink(fname)

        # Parse "Your code has been rated at X.XX/10"
        for line in (result.stdout + result.stderr).splitlines():
            if "rated at" in line and "/10" in line:
                try:
                    rating_str = line.split("rated at")[1].strip().split("/10")[0].strip()
                    rating = float(rating_str)
                    # Invert: 10 = perfect → 0.0 risk; 0 = worst → 1.0 risk
                    return float(np.clip(1.0 - rating / 10.0, 0.0, 1.0))
                except (ValueError, IndexError):
                    pass

        # No rating line — likely a syntax error or empty snippet
        # Count error lines as a proxy
        e_lines = [l for l in result.stdout.splitlines() if ": E" in l or ": W" in l]
        n_lines = max(1, len(code.splitlines()))
        return float(min(1.0, len(e_lines) / n_lines))

    except subprocess.TimeoutExpired:
        return 0.5   # timeout treated as uncertain
    except Exception as exc:
        logger.debug("Pylint error on %s: %s", snippet_id, exc)
        return 0.0
    finally:
        try:
            if "fname" in locals():
                os.unlink(fname)
        except OSError:
            pass


def score_radon_cc(code: str, snippet_id: str) -> float:
    """
    Compute cyclomatic complexity via Radon.

    Returns a defect-risk score in [0,1]:
      score = 1 - 1/(1 + avg_cc)

    Average CC per function: higher CC → higher defect risk.
    A snippet with no functions (CC=0) gets score=0.0.
    """
    try:
        from radon.complexity import cc_visit, average_complexity
        blocks = cc_visit(textwrap.dedent(code))
        if not blocks:
            return 0.0
        avg_cc = sum(b.complexity for b in blocks) / len(blocks)
        # Logistic-style mapping: CC=1→0.5, CC=5→0.83, CC=10→0.91
        return float(1.0 - 1.0 / (1.0 + avg_cc))
    except SyntaxError:
        return 0.3   # syntax error is itself a moderate defect signal
    except ImportError:
        logger.warning("radon not installed — cc_score will be 0")
        return 0.0
    except Exception as exc:
        logger.debug("Radon error on %s: %s", snippet_id, exc)
        return 0.0


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute real static-analysis baselines for TrustSE RQ1"
    )
    parser.add_argument("--data",   default="data/trab/trab_test.json",
                        help="Path to trab_test.json")
    parser.add_argument("--output", default="results/rq1/baselines.csv",
                        help="Output CSV path")
    parser.add_argument("--no-bandit",  action="store_true")
    parser.add_argument("--no-pylint",  action="store_true")
    parser.add_argument("--no-radon",   action="store_true")
    args = parser.parse_args()

    # ── Check tools ───────────────────────────────────────────────────────
    available = check_tools()
    logger.info("Tool availability: %s", available)
    if not any(available.values()):
        logger.error("No tools available. Run: pip install bandit pylint radon")
        sys.exit(1)

    # ── Load TRAB test data ───────────────────────────────────────────────
    with open(args.data) as f:
        raw = json.load(f)
    snippets = raw.get("snippets", raw if isinstance(raw, list) else [])
    n = len(snippets)
    defect_rate = sum(s.get("has_defect", False) for s in snippets) / max(1, n)

    logger.info("Scoring %d snippets (defect rate %.1f%%)", n, defect_rate * 100)

    # ── Score each snippet ────────────────────────────────────────────────
    rows: List[Dict] = []
    rng = np.random.default_rng(42)

    for i, s in enumerate(snippets):
        sid  = s.get("snippet_id", f"S{i:06d}")
        code = s.get("code", "")

        bandit  = score_bandit(code, sid)    if (available.get("bandit")  and not args.no_bandit)  else 0.0
        pylint_ = score_pylint(code, sid)    if (available.get("pylint")  and not args.no_pylint)  else 0.0
        cc      = score_radon_cc(code, sid)  if (available.get("radon")   and not args.no_radon)   else 0.0

        # SonarQube approximation: weighted combination of security + quality
        sonarqube = 0.40 * bandit + 0.60 * pylint_

        # Random and majority baselines
        random_bl  = float(rng.random())
        majority_bl = float(defect_rate)   # constant predictor = majority class probability

        rows.append({
            "snippet_id":       sid,
            "has_defect":       int(s.get("has_defect", False)),
            "sonarqube_score":  round(sonarqube, 4),
            "bandit_score":     round(bandit,    4),
            "pylint_score":     round(pylint_,   4),
            "cc_score":         round(cc,        4),
            "random_baseline":  round(random_bl, 4),
            "majority_baseline":round(majority_bl, 4),
        })

        if (i + 1) % 50 == 0 or (i + 1) == n:
            logger.info("  %d / %d scored", i + 1, n)

    # ── Save ──────────────────────────────────────────────────────────────
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "snippet_id", "has_defect",
        "sonarqube_score", "bandit_score", "pylint_score", "cc_score",
        "random_baseline", "majority_baseline",
    ]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # ── Report ────────────────────────────────────────────────────────────
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    df = pd.DataFrame(rows)
    labels = df["has_defect"].values
    print()
    print("=" * 60)
    print("REAL BASELINE SCORES — AUC-ROC Summary")
    print("(higher baseline score = more likely defective)")
    print("=" * 60)
    for col in ["sonarqube_score", "bandit_score", "pylint_score",
                "cc_score", "random_baseline", "majority_baseline"]:
        if labels.sum() > 0 and len(np.unique(labels)) > 1:
            auc = roc_auc_score(labels, df[col].values)
            print(f"  {col:<22}  AUC={auc:.4f}  "
                  f"mean(defect)={df.loc[labels==1,col].mean():.3f}  "
                  f"mean(clean)={df.loc[labels==0,col].mean():.3f}")
    print()
    print(f"  Saved → {args.output}")
    print()
    print("Next step:")
    print(f"  python experiments/rq1_defect_prediction.py \\")
    print(f"      --data  {args.data} \\")
    print(f"      --baselines {args.output}")


if __name__ == "__main__":
    main()

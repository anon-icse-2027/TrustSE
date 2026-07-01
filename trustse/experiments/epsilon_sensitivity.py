"""
experiments/epsilon_sensitivity.py
------------------------------------
Sensitivity analysis for the geometric-mean floor parameter epsilon in TrustScore.

TrustScore aggregates dimensions as  S(c) = exp(sum_i w_i * log(max(s_i, eps))),
where eps prevents log(0) when a dimension score is zero (e.g. D3 API-validity
for a fully-hallucinated snippet). eps is a free parameter that can change the
score for snippets that have a zero-valued dimension.

This experiment re-aggregates the CACHED per-dimension scores from an RQ1 run
(no re-scoring) at eps in {0.0001, 0.001, 0.01, 0.05}, computes AUC-ROC at each
eps against the real defect labels, and reports whether AUC is stable across the
range (target: dAUC < 0.02). Reading cached scores keeps this consistent with
aggregator_comparison.py and ablation_and_domination.py.

Usage:
    python experiments/epsilon_sensitivity.py \
        --per-snippet results/rq1/per_snippet_<timestamp>.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("epsilon_sensitivity")

import numpy as np
from sklearn.metrics import roc_auc_score

from trustse.config import TRUSTSCORE_WEIGHTS

EPS_VALUES = [0.0001, 0.001, 0.01, 0.05]
DEFAULT_EPS = 0.001

DIM_COLS = {
    "dim_syntactic":   "syntactic",
    "dim_semantic":    "semantic",
    "dim_api_validity": "api_validity",
    "dim_security":    "security",
    "dim_testability": "testability",
    "dim_behavioral":  "behavioral",
    "dim_style":       "style",
}


def run_sensitivity(per_snippet_path: str) -> list:
    """Re-aggregate cached per-dimension scores at each eps and compute AUC-ROC."""
    rows = list(csv.DictReader(open(per_snippet_path)))
    if not rows:
        raise ValueError(f"No rows in {per_snippet_path}")
    missing = [c for c in DIM_COLS if c not in rows[0]]
    if missing:
        raise KeyError(
            f"{per_snippet_path} is missing dimension columns {missing}. "
            "Pass the per_snippet_<ts>.csv written by rq1_defect_prediction.py."
        )
    labels = np.array([int(float(r["has_defect"])) for r in rows])
    cols = list(DIM_COLS)
    W = np.array([TRUSTSCORE_WEIGHTS[DIM_COLS[c]] for c in cols], dtype=float)
    W = W / W.sum()
    M = np.array([[float(r[c]) for c in cols] for r in rows], dtype=float)

    raw = []
    for eps in EPS_VALUES:
        scores = np.exp((np.log(np.maximum(M, eps)) * W).sum(axis=1))
        auc = float(roc_auc_score(labels, -scores))
        n_zero = int(np.any(M < eps * 1.1, axis=1).sum())
        raw.append((eps, auc, n_zero))

    base_auc = next(a for e, a, _ in raw if abs(e - DEFAULT_EPS) < 1e-12)
    return [{
        "epsilon": e,
        "auc_roc": round(a, 4),
        "delta_vs_default": round(a - base_auc, 4),
        "n_snippets_with_zero_dim": n,
        "frac_zero_dim": round(n / len(rows), 3),
    } for e, a, n in raw]


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustScore eps sensitivity (cached scores)")
    parser.add_argument("--per-snippet", dest="per_snippet", required=True,
                        help="per_snippet_<ts>.csv from rq1_defect_prediction.py")
    parser.add_argument("--output", default="results/epsilon_sensitivity.json")
    args = parser.parse_args()

    logger.info(f"eps sensitivity (re-aggregating cached scores) on {args.per_snippet}")
    results = run_sensitivity(args.per_snippet)

    print("\n" + "=" * 65)
    print("TrustScore eps-Sensitivity")
    print("=" * 65)
    print(f"  {'eps (floor)':>12}  {'AUC-ROC':>8}  {'dAUC vs default':>16}  {'0-dim snippets':>16}")
    print("  " + "-" * 63)
    for r in results:
        marker = "  <- default" if abs(r["epsilon"] - DEFAULT_EPS) < 1e-12 else ""
        pct = f"{r['frac_zero_dim']:.1%}"
        print(f"  {r['epsilon']:>12.4f}  {r['auc_roc']:>8.4f}  {r['delta_vs_default']:>+16.4f}"
              f"  {r['n_snippets_with_zero_dim']:>7} ({pct}){marker}")

    auc_range = max(r["auc_roc"] for r in results) - min(r["auc_roc"] for r in results)
    verdict = "ROBUST (dAUC < 0.02)" if auc_range < 0.02 else f"SENSITIVE (dAUC = {auc_range:.4f})"
    print(f"\n  AUC range across all eps: {auc_range:.4f}  ->  {verdict}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"sweep": results, "auc_range": round(auc_range, 4), "verdict": verdict}, f, indent=2)
    logger.info(f"Results saved -> {args.output}")


if __name__ == "__main__":
    main()

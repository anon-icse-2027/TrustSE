#!/usr/bin/env python3
"""
experiments/aggregator_comparison.py
--------------------------------------
Regenerates the numbers cited in the Formal Properties section (Proposition 1
interpretation): the comparison of the fixed multiplicative aggregator against
the arithmetic mean and against learned combiners, at the current n.

Produces:
  1. Composite AUC for the fixed weighted geometric mean (TrustScore).
  2. Composite AUC for the weighted arithmetic mean (same weights).
  3. Bootstrap 95% CI on the AUC difference (arithmetic - geometric).
  4. Cross-validated AUC for logistic regression and gradient boosting
     over the seven dimension scores.

These substantiate the claim that the fixed multiplicative form is both the
safer (Proposition 1 domination) and the empirically stronger choice at our
data scale.

Usage:
  python experiments/aggregator_comparison.py \\
      --per-snippet results/rq1/per_snippet_<timestamp>.csv

The per-snippet CSV is written by the RQ1 evaluation and contains one row per
snippet with columns: has_defect, trustscore, dim_syntactic, dim_semantic,
dim_api_validity, dim_security, dim_testability, dim_behavioral, dim_style.
"""

from __future__ import annotations
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score

DIMS = ["dim_syntactic", "dim_semantic", "dim_api_validity", "dim_security",
        "dim_testability", "dim_behavioral", "dim_style"]

# Default weights (must match config.TRUSTSCORE_WEIGHTS ordering)
WEIGHTS = np.array([0.20, 0.15, 0.20, 0.18, 0.10, 0.12, 0.05])


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregator comparison for formal section")
    ap.add_argument("--per-snippet", default=None,
                    help="Path to per_snippet CSV. If omitted, uses the most recent in results/rq1/.")
    ap.add_argument("--epsilon", type=float, default=1e-3)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    path = args.per_snippet
    if path is None:
        candidates = sorted(glob.glob("results/rq1/per_snippet_*.csv"), key=os.path.getmtime)
        if not candidates:
            print("ERROR: no per_snippet CSV found in results/rq1/. "
                  "Run rq1_defect_prediction.py first.")
            sys.exit(1)
        path = candidates[-1]
    print(f"Using per-snippet data: {path}")

    rows = list(csv.DictReader(open(path)))
    labels = np.array([int(r["has_defect"]) for r in rows])
    X = np.array([[float(r[d]) for d in DIMS] for r in rows])
    ts = np.array([float(r["trustscore"]) for r in rows])
    n = len(labels)
    print(f"n = {n}, defect rate = {labels.mean():.1%}\n")

    # ── Geometric (as scored) vs arithmetic ─────────────────────────────────
    logX = np.log(np.maximum(X, args.epsilon))
    geo = np.exp(logX @ WEIGHTS)
    arith = X @ WEIGHTS

    auc_geo = roc_auc_score(labels, -geo)      # lower score -> defect
    auc_ari = roc_auc_score(labels, -arith)
    auc_ts  = roc_auc_score(labels, -ts)       # the actual TrustScore column

    print("Composite AUC (lower score -> defect):")
    print(f"  TrustScore (as scored):       {auc_ts:.4f}")
    print(f"  Weighted geometric mean:      {auc_geo:.4f}")
    print(f"  Weighted arithmetic mean:     {auc_ari:.4f}")
    print(f"  Difference (arith - geo):     {auc_ari - auc_geo:+.4f}\n")

    # ── Bootstrap CI on (arithmetic - geometric) ───────────────────────────
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(args.bootstrap):
        idx = rng.choice(n, n, replace=True)
        if labels[idx].sum() < 5 or labels[idx].sum() > n - 5:
            continue
        try:
            g = roc_auc_score(labels[idx], -geo[idx])
            a = roc_auc_score(labels[idx], -arith[idx])
            diffs.append(a - g)
        except ValueError:
            pass
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    spans_zero = lo < 0 < hi
    print(f"Bootstrap 95% CI on AUC(arith) - AUC(geo) over {len(diffs)} resamples:")
    print(f"  [{lo:+.4f}, {hi:+.4f}]  -> {'spans zero (n.s.)' if spans_zero else 'significant'}\n")

    # ── Learned combiners: CV mean ± std AND held-out test ─────────────────
    from sklearn.model_selection import StratifiedKFold, train_test_split

    lr = LogisticRegression(max_iter=1000)
    gb = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_scores = cross_val_score(lr, X, labels, cv=skf, scoring="roc_auc")
    gb_scores = cross_val_score(gb, X, labels, cv=skf, scoring="roc_auc")
    auc_lr, std_lr = lr_scores.mean(), lr_scores.std()
    auc_gb, std_gb = gb_scores.mean(), gb_scores.std()

    print("Learned combiners over 7 dimensions (5-fold stratified CV AUC):")
    print(f"  Logistic regression:   {auc_lr:.4f} ± {std_lr:.4f}  "
          f"(folds: {', '.join(f'{s:.3f}' for s in lr_scores)})")
    print(f"  Gradient boosting:     {auc_gb:.4f} ± {std_gb:.4f}  "
          f"(folds: {', '.join(f'{s:.3f}' for s in gb_scores)})")
    print(f"  Samples per feature:   {n/7:.0f}\n")

    # Held-out test: train on 60%, test on 40% (stratified). The learned
    # combiner TRAINS, so a true held-out number is more honest than CV alone.
    Xtr, Xte, ytr, yte = train_test_split(
        X, labels, test_size=0.40, stratify=labels, random_state=42
    )
    lr.fit(Xtr, ytr); gb.fit(Xtr, ytr)
    auc_lr_ho = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])
    auc_gb_ho = roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])
    # Geometric mean on the SAME held-out test rows, for a fair comparison
    geo_te = np.exp(np.log(np.maximum(Xte, args.epsilon)) @ WEIGHTS)
    auc_geo_ho = roc_auc_score(yte, -geo_te)

    print(f"Held-out test (train 60% / test 40%, n_test={len(yte)}):")
    print(f"  Geometric mean:        {auc_geo_ho:.4f}")
    print(f"  Logistic regression:   {auc_lr_ho:.4f}")
    print(f"  Gradient boosting:     {auc_gb_ho:.4f}")
    overfit_gap = auc_gb - auc_gb_ho
    print(f"  GBM CV-vs-holdout gap: {overfit_gap:+.4f}  "
          f"({'likely overfit' if overfit_gap > 0.05 else 'stable'})\n")

    # ── LaTeX-ready summary ────────────────────────────────────────────────
    print("=" * 60)
    print("LaTeX-ready values for the Proposition 1 interpretation:")
    print("=" * 60)
    print(f"  geometric AUC         = {auc_geo:.3f}")
    print(f"  arithmetic Delta      = {auc_ari - auc_geo:+.3f}"
          f"{' (n.s.)' if spans_zero else ''}")
    print(f"  bootstrap CI          = [{lo:+.3f}, {hi:+.3f}]")
    print(f"  logistic CV AUC       = {auc_lr:.3f} ± {std_lr:.3f}")
    print(f"  gradient boost CV AUC = {auc_gb:.3f} ± {std_gb:.3f}")
    print(f"  --- held-out (40% test) ---")
    print(f"  geometric (holdout)   = {auc_geo_ho:.3f}")
    print(f"  logistic (holdout)    = {auc_lr_ho:.3f}")
    print(f"  gradient boost (holdout) = {auc_gb_ho:.3f}")
    print(f"  GBM overfit gap       = {overfit_gap:+.3f}")
    print(f"  samples/feature       = {n/7:.0f}  (n={n})")


if __name__ == "__main__":
    main()

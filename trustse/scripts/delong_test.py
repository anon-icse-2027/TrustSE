#!/usr/bin/env python3
"""
scripts/delong_test.py
=======================
DeLong's test for comparing two correlated ROC AUCs (reviewer objection #7).

The current pipeline compares baselines to TrustScore with a Wilcoxon
signed-rank test on *binarized prediction errors*. That is the wrong test
for two reasons the reviewer named:
  1. Comparing AUCs is not what Wilcoxon-on-errors measures.
  2. When a baseline emits near-constant predictions (several TRAB baselines
     have MCC=0), its error vector is degenerate and Wilcoxon returns
     identical, meaningless p-values across those baselines.

DeLong's test is the standard for comparing two AUCs computed on the SAME
samples (correlated, because both scorers see the same snippets). It uses
the raw continuous scores, not thresholded predictions.

This module:
  * computes each AUC with its DeLong variance,
  * computes the p-value for AUC(TrustScore) != AUC(baseline),
  * applies Benjamini-Hochberg correction across the baseline family.

Implementation follows Sun & Xu (2014), "Fast Implementation of DeLong's
Algorithm for Comparing the Areas Under Correlated ROC Curves," IEEE SPL,
which is the standard fast midrank formulation.

Convention: scores are oriented so HIGHER = more likely positive (defective).
TrustScore is inverted upstream (low TrustScore = likely defect), so pass it
already oriented (i.e. use 1 - TrustScore), matching how AUC is computed in
the evaluator.

Usage as a library:
    from delong_test import delong_roc_test, bh_correct
    p, auc_a, auc_b = delong_roc_test(labels, scores_trustscore, scores_baseline)

Self-test:
    python scripts/delong_test.py            # runs verification against sklearn
"""
from __future__ import annotations
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Core DeLong (Sun & Xu 2014 fast midrank implementation)
# ─────────────────────────────────────────────────────────────────────────────
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Midranks (ties averaged), as DeLong requires."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1  # average rank (1-indexed)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int):
    """
    Fast DeLong for multiple correlated ROC curves on the same samples.
    predictions_sorted_transposed: shape (k, n), each row a scorer's scores,
        ordered with all positive examples first, then negatives.
    label_1_count (m): number of positive examples (the leading columns).
    Returns (aucs shape (k,), covariance shape (k, k)).
    """
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]

    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]

    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    # np.cov returns scalar for k=1; coerce to 2D
    sx = np.atleast_2d(sx)
    sy = np.atleast_2d(sy)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(labels: np.ndarray,
                    scores_a: np.ndarray,
                    scores_b: np.ndarray) -> tuple[float, float, float]:
    """
    Two-sided DeLong test that AUC(scores_a) != AUC(scores_b) on the same
    samples. Returns (p_value, auc_a, auc_b).

    labels: 1 = positive (defective), 0 = negative.
    scores_a, scores_b: continuous, higher = more likely positive.
    """
    labels = np.asarray(labels).astype(int)
    order = (-labels).argsort(kind="mergesort")  # positives (1) first, stable
    label_1_count = int(labels.sum())

    preds = np.vstack((np.asarray(scores_a, dtype=float),
                       np.asarray(scores_b, dtype=float)))
    preds_sorted = preds[:, order]

    aucs, cov = _fast_delong(preds_sorted, label_1_count)

    # z-statistic for difference
    l = np.array([1.0, -1.0])
    var = l @ cov @ l
    if var <= 0:
        # identical scores or degenerate; difference is zero
        p = 1.0 if abs(aucs[0] - aucs[1]) < 1e-12 else 0.0
        return float(p), float(aucs[0]), float(aucs[1])
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    # two-sided normal p-value
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2.0))
    return float(p), float(aucs[0]), float(aucs[1])


# ─────────────────────────────────────────────────────────────────────────────
# Benjamini-Hochberg
# ─────────────────────────────────────────────────────────────────────────────
def bh_correct(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR correction. Returns adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity (step-up)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────
def _selftest() -> None:
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(42)
    n = 300
    labels = rng.integers(0, 2, n)
    # scorer A: informative; scorer B: weaker
    a = labels * 0.6 + rng.normal(0, 1, n)
    b = labels * 0.2 + rng.normal(0, 1, n)

    p, auc_a, auc_b = delong_roc_test(labels, a, b)
    # AUCs must match sklearn to high precision
    sk_a = roc_auc_score(labels, a)
    sk_b = roc_auc_score(labels, b)
    print("=== DeLong self-test ===")
    print(f"  AUC A: DeLong={auc_a:.6f}  sklearn={sk_a:.6f}  match={abs(auc_a-sk_a)<1e-6}")
    print(f"  AUC B: DeLong={auc_b:.6f}  sklearn={sk_b:.6f}  match={abs(auc_b-sk_b)<1e-6}")
    print(f"  p(A!=B) = {p:.4f}  (expect small, A is stronger)")
    print()

    # Identical scorers -> p should be ~1.0
    p_same, _, _ = delong_roc_test(labels, a, a.copy())
    print(f"  identical scorers p = {p_same:.4f}  (expect ~1.0)")

    # Constant baseline (the degenerate case Wilcoxon mishandled)
    const = np.full(n, 0.5)
    p_const, auc_a2, auc_c = delong_roc_test(labels, a, const)
    print(f"  vs constant baseline: AUC_const={auc_c:.3f} p={p_const:.4f} "
          f"(constant AUC should be ~0.5, p small since A is informative)")
    print()

    # BH correction sanity
    adj = bh_correct([0.01, 0.04, 0.03, 0.005])
    print(f"  BH([0.01,0.04,0.03,0.005]) = {[round(x,4) for x in adj]}")
    print()
    print("Self-test complete.")


if __name__ == "__main__":
    _selftest()

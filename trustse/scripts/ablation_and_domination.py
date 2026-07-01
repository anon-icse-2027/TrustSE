#!/usr/bin/env python3
"""
scripts/ablation_and_domination.py
====================================
Two reviewer-requested analyses computed from the per-snippet TrustScore data:

  (1) LEAVE-ONE-OUT ABLATION (reviewer objection #6)
      The cumulative fixed-order ablation ("optimal at 5D") is order-dependent.
      Leave-one-out is order-independent: drop each dimension in turn from the
      FULL set and measure the AUC change. A dimension that hurts shows a
      POSITIVE delta when removed (AUC goes up without it).

  (2) DOMINATION-FIRING COUNT (reviewer objection #4)
      The multiplicative form's domination guarantee only matters when some
      dimension is driven near its floor. This reports how often, on the real
      data, a single low dimension actually dominates the product (i.e. the
      minimum dimension is within `band` of the epsilon floor and is the
      binding constraint). If it rarely fires, the accuracy cost of the
      guarantee is small; if never, it is vacuous on this data.

Input: the per-snippet CSV the pipeline already writes, e.g.
       results/rq1/per_snippet_<ts>.csv
Expected columns: the 7 dimension scores + a binary defect label.
The script auto-detects them; override with flags if names differ.

Usage:
  python scripts/ablation_and_domination.py \
      --data results/rq1/per_snippet_1781980204.csv

  # if your column names differ:
  python scripts/ablation_and_domination.py --data ... \
      --label-col has_defect \
      --dims syntactic semantic api_validity security testability behavioral style
"""
from __future__ import annotations
import argparse
import csv
import sys
import numpy as np

# Default config — must match trustse/trustscore/scorer.py
DEFAULT_DIMS = ["syntactic", "semantic", "api_validity", "security",
                "testability", "behavioral", "style"]
DEFAULT_WEIGHTS = {"syntactic": 0.20, "semantic": 0.15, "api_validity": 0.20,
                   "security": 0.18, "testability": 0.10, "behavioral": 0.12,
                   "style": 0.05}
DEFAULT_EPSILON = 0.001


# ─────────────────────────────────────────────────────────────────────────────
def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via Mann-Whitney U (no sklearn dependency)."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), float)
    sr = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j < n and sr[j] == sr[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1
        i = j
    pos = labels == 1
    n_pos = pos.sum()
    n_neg = (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def _weighted_geomean(dim_matrix: np.ndarray, weights: np.ndarray,
                      eps: float) -> np.ndarray:
    """Weighted geometric mean across dimensions (the multiplicative form).
    dim_matrix: (n_samples, n_dims). Returns (n_samples,) TrustScore."""
    clipped = np.clip(dim_matrix, eps, 1.0)
    logs = np.log(clipped)
    w = weights / weights.sum()
    return np.exp(logs @ w)


def load(path: str, dims: list[str], label_col: str | None):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        sys.exit(f"No rows in {path}")
    cols = rows[0].keys()

    # auto-detect label column
    if label_col is None:
        for cand in ("has_defect", "label", "defect", "y", "is_defective"):
            if cand in cols:
                label_col = cand
                break
        if label_col is None:
            sys.exit(f"Could not find a label column in {list(cols)}; "
                     f"pass --label-col")

    # verify dimension columns exist
    missing = [d for d in dims if d not in cols]
    if missing:
        sys.exit(f"Dimension columns not found: {missing}\n"
                 f"Available: {list(cols)}\nPass --dims with the right names.")

    def _b(v):
        s = str(v).strip().lower()
        return 1 if s in ("1", "true", "yes", "defective", "t") else 0

    labels = np.array([_b(r[label_col]) for r in rows])
    mat = np.array([[float(r[d]) for d in dims] for r in rows])
    return labels, mat, label_col


# ─────────────────────────────────────────────────────────────────────────────
def _w(weights: dict, dim: str) -> float:
    """Look up a dimension's weight, tolerating a 'dim_' column prefix."""
    if dim in weights:
        return weights[dim]
    stripped = dim[4:] if dim.startswith("dim_") else dim
    if stripped in weights:
        return weights[stripped]
    raise KeyError(f"No weight for dimension '{dim}' (tried '{stripped}'); "
                   f"known weights: {list(weights)}")


def leave_one_out(labels, mat, dims, weights, eps):
    full = _weighted_geomean(mat, np.array([_w(weights, d) for d in dims]), eps)
    # AUC is on defect-likelihood = 1 - TrustScore (low score = defect)
    full_auc = _auc(labels, 1.0 - full)

    print("=" * 64)
    print("LEAVE-ONE-OUT ABLATION  (order-independent)")
    print("=" * 64)
    print(f"  Full 7-dimension AUC: {full_auc:.4f}")
    print()
    print(f"  {'dimension removed':20} {'AUC':>8} {'delta':>9}")
    print(f"  {'-'*20} {'-'*8} {'-'*9}")
    results = []
    for i, d in enumerate(dims):
        keep = [k for k in range(len(dims)) if k != i]
        sub = mat[:, keep]
        w = np.array([_w(weights, dims[k]) for k in keep])
        score = _weighted_geomean(sub, w, eps)
        auc = _auc(labels, 1.0 - score)
        delta = auc - full_auc      # positive = removing it HELPS (dim hurts)
        results.append((d, auc, delta))
        flag = "  <- removing helps" if delta > 0.002 else (
               "  <- removing hurts" if delta < -0.002 else "")
        print(f"  {d:20} {auc:8.4f} {delta:+9.4f}{flag}")
    print()
    print("  Interpretation: positive delta = that dimension HURTS (AUC rises")
    print("  without it); negative = it helps. Unlike the cumulative ablation,")
    print("  this is independent of the order dimensions were added.")
    print()
    return full_auc, results


def domination_count(mat, dims, weights, eps, band):
    print("=" * 64)
    print("DOMINATION-FIRING COUNT")
    print("=" * 64)
    n = mat.shape[0]
    clipped = np.clip(mat, eps, 1.0)

    # A snippet's score is "dominated" by its weakest dimension when that
    # dimension sits within `band` of the epsilon floor — the multiplicative
    # form then drives the whole score toward the floor regardless of others.
    min_dim = clipped.min(axis=1)
    near_floor = min_dim <= (eps + band)
    n_fire = int(near_floor.sum())

    # which dimension is the binding (minimum) one, among firing snippets
    argmin = clipped.argmin(axis=1)
    print(f"  Snippets: {n}")
    print(f"  Epsilon floor: {eps}   band: {band}")
    print(f"  Domination fires (min dim within band of floor): "
          f"{n_fire}/{n} = {100*n_fire/n:.1f}%")
    print()
    if n_fire == 0:
        print("  Domination NEVER fires on this data: the guarantee is vacuous")
        print("  here, so it imposes no accuracy cost (but also adds no value).")
    else:
        print("  Binding dimension among firing snippets:")
        from collections import Counter
        c = Counter(dims[argmin[k]] for k in range(n) if near_floor[k])
        for d, cnt in c.most_common():
            print(f"    {d:20} {cnt}")
        print()
        print(f"  Where domination fires, a single near-floor dimension drives")
        print(f"  the multiplicative score down regardless of the others. Since")
        print(f"  it fires on {100*n_fire/n:.1f}% of snippets, the accuracy cost of the")
        print(f"  guarantee is {'small' if n_fire/n < 0.1 else 'non-trivial'}.")
    print()
    return n_fire, n


def all_subsets(labels, mat, dims, weights, eps, holdout_frac, seed):
    """
    Exhaustive search over all non-empty subsets of dimensions.

    IMPORTANT METHODOLOGICAL NOTE: selecting the best subset by AUC on the
    SAME data you evaluate on is in-sample optimization, and a reviewer will
    (rightly) discount it (objection #6: "if any were set by consulting TRAB,
    the result is partly in-sample"). To make the claim defensible, this
    selects the best subset on a TRAIN split and reports its AUC on a held-out
    TEST split. Report the held-out number, not the train-optimal one.
    """
    from itertools import combinations
    n_dims = len(dims)
    rng = np.random.default_rng(seed)

    # stratified-ish split: shuffle indices, split by fraction
    idx = np.arange(len(labels))
    rng.shuffle(idx)
    n_test = int(round(len(labels) * holdout_frac))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    y_tr, y_te = labels[train_idx], labels[test_idx]
    X_tr, X_te = mat[train_idx], mat[test_idx]

    print("=" * 64)
    print("ALL-SUBSETS ABLATION  (train-selected, held-out evaluation)")
    print("=" * 64)
    print(f"  Dimensions: {n_dims}  ->  {2**n_dims - 1} non-empty subsets")
    print(f"  Train: {len(train_idx)}   Held-out test: {len(test_idx)}  "
          f"(seed {seed})")
    print()

    def subset_auc(X, y, cols):
        w = np.array([_w(weights, dims[c]) for c in cols])
        score = _weighted_geomean(X[:, cols], w, eps)
        return _auc(y, 1.0 - score)

    # full set as the reference
    full_cols = list(range(n_dims))
    full_tr = subset_auc(X_tr, y_tr, full_cols)
    full_te = subset_auc(X_te, y_te, full_cols)

    # search: pick best subset on TRAIN
    best_tr_auc, best_cols = -1.0, full_cols
    rows = []
    for k in range(1, n_dims + 1):
        for cols in combinations(range(n_dims), k):
            cols = list(cols)
            a_tr = subset_auc(X_tr, y_tr, cols)
            rows.append((cols, a_tr))
            if a_tr > best_tr_auc:
                best_tr_auc, best_cols = a_tr, cols

    best_te = subset_auc(X_te, y_te, best_cols)
    best_names = [dims[c] for c in best_cols]

    print(f"  Full {n_dims}-dim set:   train AUC {full_tr:.4f}   "
          f"held-out AUC {full_te:.4f}")
    print(f"  Train-best subset:  {best_names}")
    print(f"     -> train AUC {best_tr_auc:.4f}   held-out AUC {best_te:.4f}")
    print()
    if best_te <= full_te + 0.005:
        print("  The train-selected subset does NOT beat the full set on held-out")
        print("  data: subset selection does not generalize, so the honest claim")
        print("  is that all dimensions are retained (the full instrument). This")
        print("  is the conservative, reviewer-safe outcome.")
    else:
        print(f"  The selected subset beats the full set on held-out data by")
        print(f"  {best_te - full_te:+.4f}. Report the HELD-OUT number ({best_te:.3f}),")
        print(f"  not the train-optimal one, and state the train/test protocol.")
    print()
    # also show top-5 train subsets for transparency
    rows.sort(key=lambda r: -r[1])
    print("  Top-5 subsets by TRAIN AUC (for transparency):")
    for cols, a in rows[:5]:
        print(f"    {a:.4f}  {[dims[c] for c in cols]}")
    print()
    print("  CAUTION: do not report the train-optimal AUC as the headline; it")
    print("  is optimistically biased by the selection. The held-out AUC of the")
    print("  selected subset is the defensible number.")
    print()
    return best_names, best_te, full_te


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="per-snippet results CSV")
    ap.add_argument("--dims", nargs="+", default=DEFAULT_DIMS)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    ap.add_argument("--band", type=float, default=0.05,
                    help="how close to the floor counts as 'dominated' (default 0.05)")
    ap.add_argument("--all-subsets", action="store_true",
                    help="exhaustive subset search (train-selected, held-out eval)")
    ap.add_argument("--holdout-frac", type=float, default=0.4,
                    help="held-out test fraction for --all-subsets (default 0.4)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    weights = DEFAULT_WEIGHTS
    labels, mat, lc = load(args.data, args.dims, args.label_col)
    print(f"\nLoaded {len(labels)} snippets, label column '{lc}', "
          f"{mat.shape[1]} dimensions: {args.dims}\n")

    leave_one_out(labels, mat, args.dims, weights, args.epsilon)
    domination_count(mat, args.dims, weights, args.epsilon, args.band)
    if args.all_subsets:
        all_subsets(labels, mat, args.dims, weights, args.epsilon,
                    args.holdout_frac, args.seed)

    print("LaTeX-ready summary lines:")
    print("  (paste the LOO deltas into the ablation discussion, and the")
    print("   domination percentage into the aggregator paragraph for obj. #4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

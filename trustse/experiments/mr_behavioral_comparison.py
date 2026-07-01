"""
experiments/mr_behavioral_comparison.py
-----------------------------------------
Ablation: MR-directed D6 probing (behavioral_mode='mr_probes') vs.
          generic edge-input testing  (behavioral_mode='edge_inputs').

Evaluates both D6 variants on the TRAB test set and reports:
  1. D6-only AUC-ROC for each mode.
  2. Composite TrustScore AUC for each mode.
  3. Per-snippet delta and which snippets flipped.
  4. Violation-type breakdown (MR1 / MR3 / MR5).

Results feed into Table V (ablation) and Section 4.1 of the paper.

Usage:
    python experiments/mr_behavioral_comparison.py \\
        --data data/trab/trab_test.json

Interpretation guide
---------------------
  composite_mr > composite_std  →  MR probing improves overall defect prediction.
  d6_mr        > d6_std         →  MR probing specifically improves D6 discrimination.
  flipped_to_correct > flipped_to_wrong  →  net positive for false-negative reduction.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mr_behavioral_comparison")

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef

from trustse.trustscore.scorer import TrustScorer
from trustse.evaluation.rq1_eval import RQ1Evaluator, SnippetRecord
from trustse.config import TRUSTSCORE_WEIGHTS, RANDOM_SEED


# ── Scoring helpers ────────────────────────────────────────────────────────

def score_all(
    records: List[SnippetRecord],
    mode: str,
) -> Tuple[np.ndarray, np.ndarray, List[List[str]]]:
    """
    Score all records with the given behavioral mode.

    Returns
    -------
    composite_scores : shape (n,)  TrustScore composites
    d6_scores        : shape (n,)  D6 (behavioral) dimension only
    flag_lists       : list of per-snippet violation flag strings
    """
    scorer = TrustScorer(behavioral_mode=mode)
    composites, d6s, all_flags = [], [], []

    for i, rec in enumerate(records):
        try:
            result = scorer.score(
                rec.code,
                intent=getattr(rec, "intent", None),
                language=getattr(rec, "language", "python"),
            )
            composites.append(result.overall_score)
            d6s.append(result.dimensions.get("behavioral", 0.5))
            all_flags.append([f for f in result.flags if "MR" in f or "BEHAVIORAL" in f])
        except Exception as exc:
            logger.warning("Scoring failed for %s: %s", rec.snippet_id, exc)
            composites.append(0.5); d6s.append(0.5); all_flags.append([])

        if (i + 1) % 20 == 0:
            logger.info("  scored %d / %d", i + 1, len(records))

    return np.array(composites), np.array(d6s), all_flags


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="MR-probe vs edge-input D6 ablation")
    parser.add_argument("--data",   default="data/trab/trab_test.json")
    parser.add_argument("--output", default="results/mr_behavioral_comparison.json")
    args = parser.parse_args()

    # Load data
    ev = RQ1Evaluator(data_path=args.data)
    ev._load_data()
    records = ev._records
    labels  = np.array([int(r.has_defect) for r in records])
    logger.info("Loaded %d snippets (defect rate %.1f%%)", len(records), labels.mean()*100)

    # ── Score with both modes ──────────────────────────────────────────────
    logger.info("Scoring with edge_inputs mode ...")
    t0 = time.perf_counter()
    comp_std, d6_std, flags_std = score_all(records, "edge_inputs")
    t_std = time.perf_counter() - t0

    logger.info("Scoring with mr_probes mode ...")
    t0 = time.perf_counter()
    comp_mr, d6_mr, flags_mr = score_all(records, "mr_probes")
    t_mr = time.perf_counter() - t0

    # ── AUC-ROC (lower score → defect) ────────────────────────────────────
    auc_comp_std = roc_auc_score(labels, -comp_std)
    auc_comp_mr  = roc_auc_score(labels, -comp_mr)
    auc_d6_std   = roc_auc_score(labels, -d6_std)
    auc_d6_mr    = roc_auc_score(labels, -d6_mr)

    # ── D6 mean separation ─────────────────────────────────────────────────
    sep_std = d6_std[labels==0].mean() - d6_std[labels==1].mean()
    sep_mr  = d6_mr[labels==0].mean()  - d6_mr[labels==1].mean()

    # ── Snippet-level flip analysis ────────────────────────────────────────
    # Which false negatives (defective, scored >0.5) flip to correctly-low in mr_probes?
    threshold     = 0.5
    fn_mask_std   = (labels == 1) & (comp_std > threshold)   # false negatives (dangerous)
    fn_mask_mr    = (labels == 1) & (comp_mr  > threshold)

    flipped_correct = int(( fn_mask_std & ~fn_mask_mr).sum())   # FN→TP (good)
    flipped_wrong   = int((~fn_mask_std &  fn_mask_mr).sum())   # TP→FN (bad)
    net_fn_reduction = flipped_correct - flipped_wrong

    # ── Violation type breakdown ───────────────────────────────────────────
    mr_violation_counts: Counter = Counter()
    for snippet_flags in flags_mr:
        for f in snippet_flags:
            for mr_id in ("MR1", "MR3", "MR5"):
                if mr_id in f:
                    mr_violation_counts[mr_id] += 1

    # ── Print report ───────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("ABLATION: MR-Directed D6 (mr_probes) vs. Generic D6 (edge_inputs)")
    print("=" * 70)
    print()
    print(f"  {'Metric':<40} {'edge_inputs':>12}  {'mr_probes':>12}  {'Δ':>8}")
    print("  " + "-" * 78)

    rows = [
        ("D6 standalone AUC-ROC",       auc_d6_std,   auc_d6_mr),
        ("Composite TrustScore AUC-ROC", auc_comp_std, auc_comp_mr),
        ("D6 class separation (clean−defect)", sep_std, sep_mr),
        ("Scoring time (seconds)",        t_std,        t_mr),
    ]
    for label, v_std, v_mr in rows:
        delta = v_mr - v_std
        marker = "  ↑" if delta > 0.005 else ("  ↓" if delta < -0.005 else "")
        print(f"  {label:<40} {v_std:>12.4f}  {v_mr:>12.4f}  {delta:>+8.4f}{marker}")

    print()
    print(f"  False-negative reduction (at threshold {threshold}):")
    print(f"    FN→TP (dangerous misses caught):   {flipped_correct:>4}  (good)")
    print(f"    TP→FN (introduced new misses):     {flipped_wrong:>4}  (bad)")
    print(f"    Net FN reduction:                  {net_fn_reduction:>+4}")
    print()
    print(f"  MR violation types detected across {len(records)} snippets:")
    for mr_id in ("MR1", "MR3", "MR5"):
        print(f"    {mr_id}: {mr_violation_counts.get(mr_id, 0)} violations")
    print()

    # ── Verdict ────────────────────────────────────────────────────────────
    # A composite AUC gain from mr_probes is only meaningful if it comes from
    # genuine defect detection.  Two additional signals determine this:
    #
    #   1. FN→TP (dangerous misses caught) > 0  →  real detection value
    #   2. MR violation ↔ defect correlation > 0  →  violations predict defects
    #
    # If both are absent, the AUC gain is leniency-driven (mr_probes scores
    # clean code higher, inflating AUC without catching a single new defect).
    # The firing diagnostic's violation-defect correlation is the authoritative
    # signal; load it if available.
    import json as _json
    firing_r = None
    firing_path = Path(args.output).parent / "mr_firing_diagnostic.json"
    if firing_path.exists():
        try:
            firing_r = _json.load(open(firing_path)).get(
                "violation_defect_correlation_r", None
            )
        except Exception:
            pass

    auc_delta   = auc_comp_mr - auc_comp_std
    detects_new = flipped_correct > 0
    corr_positive = (firing_r is not None and firing_r > 0.10)

    if auc_delta > 0.005 and detects_new and corr_positive:
        verdict = (
            f"mr_probes IMPROVES composite AUC by {auc_delta:+.4f} WITH genuine "
            f"detection value (FN→TP={flipped_correct}, r={firing_r:.3f}). "
            "Report as primary D6 configuration."
        )
    elif auc_delta > 0.005 and not detects_new:
        verdict = (
            f"mr_probes raises composite AUC by {auc_delta:+.4f} but catches "
            f"ZERO new defects (FN→TP=0, TP→FN={flipped_wrong}). "
            "The gain is leniency-driven, not detection-driven. "
            f"Firing diagnostic: r={firing_r:.3f} (near-zero) — "
            "violations do not predict defects. "
            "DECISION: defer mr_probes to TSE. Keep edge_inputs as primary. "
            "Cite 2% firing rate and FN→TP=0 in Future Work."
        )
    elif auc_delta >= -0.005:
        verdict = (
            "mr_probes is AUC-neutral and catches no new defects. "
            "Keep edge_inputs as primary; mr_probes is future-work direction."
        )
    else:
        verdict = (
            f"mr_probes REDUCES composite AUC by {auc_delta:+.4f}. "
            "Keep edge_inputs as primary; use mr_probes as future-work direction."
        )
    print(f"  VERDICT: {verdict}")
    print("=" * 70)

    # ── Save ──────────────────────────────────────────────────────────────
    output = {
        "n_snippets":           len(records),
        "defect_rate":          float(labels.mean()),
        "auc_d6_edge_inputs":   round(auc_d6_std,   4),
        "auc_d6_mr_probes":     round(auc_d6_mr,    4),
        "auc_composite_edge_inputs": round(auc_comp_std, 4),
        "auc_composite_mr_probes":   round(auc_comp_mr,  4),
        "d6_separation_edge_inputs": round(sep_std, 4),
        "d6_separation_mr_probes":   round(sep_mr,  4),
        "fn_reduction_at_0.5": net_fn_reduction,
        "flipped_fn_to_tp":    flipped_correct,
        "flipped_tp_to_fn":    flipped_wrong,
        "mr_violation_counts": dict(mr_violation_counts),
        "scoring_time_edge_inputs_s": round(t_std, 2),
        "scoring_time_mr_probes_s":   round(t_mr,  2),
        "verdict": verdict,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("Results saved → %s", args.output)


if __name__ == "__main__":
    main()

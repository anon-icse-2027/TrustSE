#!/usr/bin/env python3
"""
experiments/rq1_defect_prediction.py
--------------------------------------
RQ1: Can TrustScore accurately predict downstream defect rates?

End-to-end experiment runner. Generates a self-contained synthetic TRAB
dataset if no real data is available, runs the full evaluation pipeline,
produces Tables II–V and Figures 1–3 from the paper.

Usage:
  python experiments/rq1_defect_prediction.py
  python experiments/rq1_defect_prediction.py --data data/trab/trab_dataset.json
  python experiments/rq1_defect_prediction.py --n-snippets 500 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

# Make the package importable from the experiments/ directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from trustse.config import RANDOM_SEED, RESULTS_DIR, FIGURES_DIR
from trustse.trustscore.scorer import TrustScorer
from trustse.evaluation.rq1_eval import RQ1Evaluator
from trustse.evaluation.visualization import (
    plot_trustscore_radar, plot_roc_curves, plot_ablation
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rq1_experiment")




def main():
    parser = argparse.ArgumentParser(description="RQ1 Defect Prediction Experiment")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to TRAB-test JSON (auto-generates if absent)")
    parser.add_argument("--n-snippets", type=int, default=200,
                        help="Number of synthetic snippets (ignored if --data given)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--embeddings", action="store_true",
                        help="Use CodeBERT for semantic scoring (slower)")
    parser.add_argument(
        "--baselines",
        default=None,
        dest="baselines",
        help=(
            "Path to pre-computed baselines CSV (from scripts/run_real_baselines.py). "
            "If omitted, synthetic baselines are generated — adequate for testing "
            "but not suitable for final paper results."
        ),
    )
    parser.add_argument(
        "--behavioral-mode",
        choices=["edge_inputs", "mr_probes"],
        default="edge_inputs",
        dest="behavioral_mode",
        help=(
            "D6 behavioral scoring strategy.\n"
            "  edge_inputs  (default) — generic edge values, crash/determinism checks.\n"
            "  mr_probes    (novel)   — MR-directed probing; applies MetaTest-AI MRs\n"
            "                          (MR1/MR3/MR5) to each extracted function."
        ),
    )
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    # ── Prepare data ───────────────────────────────────────────────────────
    if not args.data:
        parser.error(
            "--data is required. Point it at data/trab/trab_test_clean.json "
            "(the 265-snippet evaluation set used in the paper). Synthetic-data "
            "generation has been removed to prevent accidentally reproducing "
            "fabricated numbers."
        )
    data_path = args.data

    # ── Run evaluation ─────────────────────────────────────────────────────
    logger.info(f"Running RQ1 evaluation on: {data_path}")
    logger.info(f"Behavioral mode: {args.behavioral_mode}")
    ev = RQ1Evaluator(
        data_path=data_path,
        baselines_path=args.baselines,
        use_embeddings=args.embeddings,
        behavioral_mode=args.behavioral_mode,
    )
    if args.baselines:
        logger.info(f"Using real baselines from: {args.baselines}")
    else:
        logger.warning(
            "No --baselines file provided; using synthetic scores. "
            "Run scripts/run_real_baselines.py for paper-quality results."
        )
    results = ev.run(save_results=True)

    # ── TABLE I: Dataset Statistics ───────────────────────────────────────
    summary = results["rq1_summary"]
    lang_b  = results.get("language_breakdown", {})
    print("\n" + "=" * 65)
    print("TABLE I: TRAB Dataset Statistics")
    print("=" * 65)
    print(f"  Total snippets (test split)    : {summary['n_snippets']}")
    print(f"  Defect rate                    : {summary['defect_rate']:.1%}")
    print(f"  N defective / N clean          : {int(summary['n_snippets']*summary['defect_rate'])} / {int(summary['n_snippets']*(1-summary['defect_rate']))}")
    if lang_b:
        print(f"  Languages                      :")
        for lang, stat in lang_b.items():
            print(f"    {lang:<12}  n={stat['n']:>4}  defect_rate={stat['defect_rate']:.1%}  mean_TrustScore={stat.get('mean_trustscore', float('nan')):.4f}")
    print(f"  Annotation model               : Claude Sonnet 4.6 (batch)")
    print(f"  Random seed                    : 42")

    # ── Print summary table ───────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("TABLE II: RQ1 Main Results")
    print("=" * 65)
    header = f"{'Technique':<28} {'AUC-ROC':>8} {'F1':>7} {'MCC':>7} {'AP':>7}"
    print(header)
    print("-" * 65)
    for name, r in results["technique_results"].items():
        marker = " ◀ TrustSE" if name.startswith("TrustSE") else ""
        print(
            f"{name:<28} {r['auc_roc']:>8.3f} {r['f1']:>7.3f} "
            f"{r['mcc']:>7.3f} {r['ap']:>7.3f}{marker}"
        )

    print("\n" + "=" * 65)
    print("TABLE V: Ablation Study (cumulative AUC-ROC)")
    print("  ⚑ marks the peak-AUC (optimal) configuration.")
    print("=" * 65)
    abl      = results["ablation_study"]
    peak_auc = max(r["auc_roc"] for r in abl)
    peak_nd  = next(r["n_dimensions"] for r in abl if r["auc_roc"] == peak_auc)

    for i, row in enumerate(abl):
        dims     = " + ".join(row["dimensions"])
        nd, auc  = row["n_dimensions"], row["auc_roc"]
        prev_auc = abl[i-1]["auc_roc"] if i > 0 else auc

        # All annotations are data-driven; no hardcoded dimension numbers
        if auc == peak_auc:
            suffix = "  ⚑ OPTIMAL"
        elif i > 0 and auc < prev_auc:
            dim_added = row["dimensions"][-1]
            suffix = f"  ← {dim_added} hurts ({auc - prev_auc:+.3f} vs {nd-1}D)"
        else:
            suffix = ""

        print(f"[{nd}D] {dims:<50} AUC={auc:.3f}{suffix}")

    peak_dims = next(r["dimensions"] for r in abl if r["n_dimensions"] == peak_nd)
    full_nd   = max(r["n_dimensions"] for r in abl)
    print()
    print(f"  Optimal: {peak_nd}D  ({' + '.join(peak_dims)}).")
    print(f"  Dimensions beyond {peak_nd}D reduce AUC — all {full_nd}D retained for completeness.")

    print("\n" + "=" * 65)
    print("TABLE III: Statistical Tests (BH-corrected)")
    print("=" * 65)
    for t in results.get("statistical_tests", []):
        sig = "✓" if t.get("significant_corrected") else "✗"
        print(
            f"{sig} {t.get('test','?'):40} p={t.get('p_corrected',1.0):.4f} "
            f"δ={t.get('effect_size',0.0):.3f} ({t.get('effect_magnitude','?')})"
        )

    # ── Leave-one-out ablation (order-independent, for §IV-A4) ─────────────
    loo = results.get("leave_one_out", {})
    if loo:
        print("\n" + "=" * 65)
        print("LEAVE-ONE-OUT ABLATION (order-independent, for §IV-A4)")
        print(f"  Full 7-D AUC = {loo['full_auc']:.3f}  (equals the headline).")
        print("  delta = AUC(without dim) - AUC(full);  delta<0 => dimension contributes.")
        print("=" * 65)
        print(f"  {'Removed':<14} {'AUC w/o':>9} {'delta':>8}  role")
        print("  " + "-" * 46)
        for r in loo["per_dimension"]:
            role = "contributes" if r["contributes"] else "no improvement"
            print(f"  {r['removed']:<14} {r['auc_without']:>9.3f} {r['delta_auc']:>+8.3f}  {role}")
        print(f"\n  Contributing:     {', '.join(loo['contributing']) or '(none)'}")
        print(f"  Non-contributing: {', '.join(loo['non_contributing']) or '(none)'}")
        
    # ── Figures ────────────────────────────────────────────────────────────
    if not args.no_figures:
        try:
            # Fig 1: Sample TrustScore radar
            sample_dims = {
                "syntactic": 0.97, "semantic": 0.72, "api_validity": 0.61,
                "security": 0.88, "testability": 0.79, "behavioral": 0.83, "style": 0.65,
            }
            plot_trustscore_radar(sample_dims)
            plot_roc_curves(results)
            plot_ablation(results.get("ablation_study", []))
            logger.info(f"Figures saved to {FIGURES_DIR}")
        except ImportError:
            logger.warning("matplotlib not installed; skipping figure generation")

    # ── TABLE VI: Threshold Sensitivity ───────────────────────────────────
    thr = results.get("threshold_sensitivity", [])
    if thr:
        print("\n" + "=" * 65)
        print("TABLE VI: TrustScore Threshold Sensitivity")
        print("  (predict defect when TrustScore < threshold)")
        print("=" * 65)
        print(f"  {'Threshold':>10} {'F1':>8} {'MCC':>8} {'Precision':>10} {'Recall':>8}")
        print("  " + "-" * 50)
        for row in thr:
            marker = " ◀ peak MCC" if row.get("mcc") == max(r.get("mcc", 0) for r in thr) else ""
            print(f"  {row['threshold']:>10.2f} {row['f1']:>8.4f} {row['mcc']:>8.4f} "
                  f"{row['precision']:>10.4f} {row['recall']:>8.4f}{marker}")

    print(f"\nResults saved to {RESULTS_DIR}/rq1/")
    print(f"Figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()

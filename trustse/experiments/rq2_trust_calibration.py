#!/usr/bin/env python3
"""
experiments/rq2_trust_calibration.py
--------------------------------------
RQ2: How do developer trust dynamics evolve, and what UI designs
reliably produce calibrated trust without impairing productivity?

Runs the controlled study simulation + longitudinal analysis.
Produces Tables VIII–X and Figures 4–5.

Usage:
  python experiments/rq2_trust_calibration.py
  python experiments/rq2_trust_calibration.py --data data/study_records.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from trustse.config import RANDOM_SEED, RESULTS_DIR, FIGURES_DIR
from trustse.evaluation.rq2_eval import RQ2Evaluator
from trustse.evaluation.visualization import (
    plot_reliability_diagrams, plot_longitudinal_ece
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rq2_experiment")


def main():
    parser = argparse.ArgumentParser(description="RQ2 Trust Calibration Study")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to study records JSON (uses synthetic if absent)")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    ev = RQ2Evaluator(data_path=args.data)
    results = ev.run(save_results=True, synthetic=(args.data is None))

    # Print condition comparison table
    print("\n" + "=" * 70)
    print("TABLE VIII: RQ2 — ECE by Condition (mean ± std)")
    print("=" * 70)
    cond_analysis = results.get("condition_analysis", {})
    # ── TABLE VIII: ECE by Condition ─────────────────────────────────────
    # Primary source: condition_analysis["ece"]["descriptives"]
    # Fallback: compute directly from participant_summaries (handles adaptive bins)
    ece_desc = cond_analysis.get("ece", {}).get("descriptives", {})
    if not ece_desc:
        # Recompute from participant_summaries directly
        import numpy as np
        from collections import defaultdict
        groups: dict = defaultdict(list)
        for p in results.get("participant_summaries", []):
            v = p.get("ece", float("nan"))
            if v == v:   # not NaN
                groups[p.get("condition", "unknown")].append(v)
        ece_desc = {}
        for cond, vals in groups.items():
            arr = np.array(vals)
            ece_desc[cond] = {
                "mean": float(arr.mean()),  "std": float(arr.std()),
                "n": len(arr), "median": float(np.median(arr)),
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
            }

    # Build ACE descriptives for side-by-side comparison (addresses ECE-bias literature)
    ace_desc = cond_analysis.get("ace", {}).get("descriptives", {})
    if not ace_desc:
        from collections import defaultdict
        import numpy as np
        groups_ace: dict = defaultdict(list)
        for p in results.get("participant_summaries", []):
            v = p.get("ace", float("nan"))
            if v == v:
                groups_ace[p.get("condition", "unknown")].append(v)
        ace_desc = {}
        for cond, vals in groups_ace.items():
            arr = np.array(vals)
            if len(arr):
                ace_desc[cond] = {"mean": float(arr.mean()), "std": float(arr.std())}

    # Prefer pooled condition-level ECE (n=480 per condition, stable 10-bin estimate)
    # matching the reliability diagrams.  Per-participant average shown for reference.
    pooled_ece = cond_analysis.get("pooled_condition_ece", {})
    pooled_ace = cond_analysis.get("pooled_condition_ace", {})

    if pooled_ece:
        print(f"  {'Condition':<22} {'ECE(pooled)':>12}  {'ACE(pooled)':>12}  {'ECE(avg±sd)':>12}")
        print("  " + "-" * 66)
        print("  (Pooled=all 480 condition interactions; avg=mean of 60 per-participant estimates)")
        print("  (ECE=fixed-width bins; ACE=equal-mass bins — Kumar et al. NeurIPS 2019)")
        for cond in sorted(pooled_ece.keys()):
            pece = pooled_ece.get(cond, float("nan"))
            pace = pooled_ace.get(cond, float("nan"))
            desc = ece_desc.get(cond, {})
            avg_ece = desc.get("mean", float("nan"))
            std_ece = desc.get("std", float("nan"))
            n = desc.get("n", 0)
            print(
                f"  {cond:<22} {pece:>12.4f}  {pace:>12.4f}  "
                f"{avg_ece:>7.4f}±{std_ece:.4f} (n={n})"
            )
    elif ece_desc:
        print(f"  {'Condition':<22} {'ECE':>8}  {'±sd':>6}  {'ACE':>8}  {'±sd':>6}  {'n':>4}")
        print("  " + "-" * 62)
        print("  (ECE=fixed-width bins; ACE=equal-mass bins — Kumar et al. NeurIPS 2019)")
        for cond, desc in ece_desc.items():
            if desc:
                ace = ace_desc.get(cond, {})
                print(
                    f"  {cond:<22} {desc.get('mean',0):>8.3f}  {desc.get('std',0):>6.3f}"
                    f"  {ace.get('mean', float('nan')):>8.3f}  {ace.get('std', float('nan')):>6.3f}"
                    f"  {desc.get('n',0):>4}"
                )
    else:
        print("  [Table VIII: ECE/ACE not yet available — run with current codebase]")

    print("\nTABLE IX: Expertise × Condition ECE Interaction")
    print("=" * 70)
    print("  Note: per-participant ECE, stratified by expertise (pooling would")
    print("  dissolve the expertise dimension). Higher variance than Table VIII's")
    print("  pooled estimate; read as directional, not absolute.")
    ix_data = results.get("expertise_condition_interaction", {})
    if ix_data:
        print(f"  {'Expertise':<14} {'ECE_Control':>12} {'ECE_CollabLens':>15} {'Δ ECE':>8} {'Better':>8}")
        print("  " + "-" * 60)
        for exp, data in ix_data.items():
            ctrl = data.get("ece_control", float("nan"))
            full = data.get("ece_full_collablens", data.get("ece_collablens", float("nan")))
            delta = data.get("ece_improvement", ctrl - full if ctrl == ctrl and full == full else float("nan"))
            better = "CollabLens" if delta > 0 else "Control"
            print(f"  {exp:<14} {ctrl:>12.3f} {full:>15.3f} {delta:>8.3f} {better:>8}")
    else:
        print("  [Table IX: expertise × condition data not available]")

    print("\nTABLE X: Longitudinal ECE Trend (illustrative 6-month simulation)")
    print("=" * 70)
    print("  Note: per-condition pooled ECE per month (consistent with Table VIII).")
    print(f"  {'Month':<8} {'ECE_CollabLens':>16} {'ECE_Control':>14} {'Δ ECE':>8}")
    for row in results.get("longitudinal_trend", []):
        print(
            f"  {row['month']:<8} {row['ece_collablens']:>16.3f} "
            f"{row['ece_control']:>14.3f} {row['delta']:>8.3f}"
        )

    if not args.no_figures:
        try:
            plot_reliability_diagrams(results.get("condition_analysis", {}))
            plot_longitudinal_ece(results.get("longitudinal_trend", []))
            logger.info(f"Figures saved to {FIGURES_DIR}")
        except ImportError:
            logger.warning("matplotlib not installed; skipping figures")

    print(f"\nResults saved to {RESULTS_DIR}/rq2/")


if __name__ == "__main__":
    main()

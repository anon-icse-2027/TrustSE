#!/usr/bin/env python3
"""
experiments/rq3_ai_testing.py
-------------------------------
RQ3: What testing oracles and coverage criteria are adequate for
AI-integrated software systems?

Runs MetaTest-AI against 4 classical baselines on 20 synthetic AI systems
with 50 seeded faults each. Produces Tables VI–VII and Figure 6.

Usage:
  python experiments/rq3_ai_testing.py
  python experiments/rq3_ai_testing.py --n-systems 5   # quick smoke test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from trustse.config import RANDOM_SEED, RESULTS_DIR, FIGURES_DIR
from trustse.evaluation.rq3_eval import RQ3Evaluator
from trustse.evaluation.visualization import plot_fdr_heatmap

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rq3_experiment")


def main():
    parser = argparse.ArgumentParser(description="RQ3 AI System Testing")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    ev = RQ3Evaluator()
    results = ev.run(synthetic=True, save_results=True)

    # ── TABLE IV: AIC-Coverage Composite Weights ─────────────────────────
    from trustse.metatest.ai_coverage import _AIC_WEIGHTS
    print("\n" + "=" * 70)
    print("TABLE IV: AIC-Coverage Composite Weights")
    print("=" * 70)
    print(f"  {'Criterion':<38} {'Weight':>8}  {'Rationale'}")
    print("  " + "-" * 66)
    rationale = {
        "nc":  "Neuron Coverage (DeepXplore baseline)",
        "mcc": "Metamorphic Condition Coverage (primary metamorphic signal; design prior)",
        "dc":  "Decision Boundary Coverage (boundary probing)",
        "cc":  "Confidence Calibration Coverage (uncertainty sampling)",
    }
    for criterion, weight in _AIC_WEIGHTS.items():
        print(f"  {'AIC-' + criterion.upper():<38} {weight:>8.2f}  {rationale.get(criterion, '')}")
    print(f"  {'TOTAL':38} {sum(_AIC_WEIGHTS.values()):>8.2f}")
    print(f"\n  Weights are a DESIGN PRIOR (not correlation-fitted): MCC carries the")
    print(f"  highest weight (0.45) as the primary metamorphic signal. The empirical")
    print(f"  AIC-FDR correlation on these 20 synthetic SUTs is weak and non-significant")
    print(f"  (see Table VII), and MCC has near-zero variance across SUTs (see Table XIII).")

    print("\n" + "=" * 70)
    print("TABLE XI: RQ3 — Fault Detection Rate by Technique (mean ± std)")
    print("=" * 70)
    agg = results.get("aggregate", {})
    for tech, desc in agg.items():
        if isinstance(desc, dict):
            print(
                f"  {tech:<30} FDR={desc.get('mean',0):.3f} "
                f"(±{desc.get('std',0):.3f}, 95% CI "
                f"[{desc.get('ci_low',0):.3f}, {desc.get('ci_high',0):.3f}])"
            )

    print("\nTABLE XII: Statistical Tests (BH-corrected, MetaTest-AI vs baselines)")
    print("=" * 70)
    for t in results.get("statistical_tests", []):
        sig = "✓" if t.get("significant_corrected") else "✗"
        print(
            f"  {sig} {t.get('test','?'):45} "
            f"p={t.get('p_corrected',1.0):.4f} "
            f"δ={t.get('effect_size',0):.3f} ({t.get('effect_magnitude','?')})"
        )

    print("\nTABLE VII: MetaTest-AI FDR by Fault Type")
    print("=" * 70)
    for ft, data in results.get("fault_type_analysis", {}).items():
        print(f"  {ft:<35} FDR={data.get('metatest_ai_fdr',0):.3f}")

    # ── AIC–FDR correlation ────────────────────────────────────────────────
    corr = results.get("aic_fdr_correlation", {})
    sig  = "✓ significant" if corr.get("significant_corrected") or corr.get("significant") else "✗ not significant"
    print(f"\n  AIC–FDR (point-biserial): r={corr.get('statistic','?')}"
          f"  p={corr.get('p_value','?')}  n={corr.get('n','?')}  → {sig}")

    # ── TABLE XIII: AIC Component Correlation Matrix ───────────────────────
    cc = results.get("aic_component_correlation", {})
    if cc:
        print("\n" + "=" * 70)
        print("TABLE XIII: AIC Sub-Criterion Pairwise Correlation (Pearson r, n=20 systems)")
        print("  Tests independence assumption implicit in the weighted-sum composite.")
        print("  |r| > 0.60 → potential double-counting of that behavioural signal.")
        print("=" * 70)
        criteria = cc.get("criteria", [])
        mat = cc.get("correlation_matrix", {})
        header = f"  {'':6}" + "".join(f"{c.upper():>8}" for c in criteria)
        print(header)
        print("  " + "-" * (6 + 8 * len(criteria)))
        for c1 in criteria:
            row = f"  {c1.upper():<6}"
            for c2 in criteria:
                val = mat.get(c1, {}).get(c2, float("nan"))
                marker = " !" if c1 != c2 and abs(val) > 0.6 else "  "
                row += f"{val:>7.3f}{marker}" if val == val else f"{'nan':>7}  "
            print(row)
        print(f"\n  {cc.get('interpretation', '')}")
        print("  (! = |r| > 0.60, potential double-counting)")
        constant = [c for c in criteria
                    if all(mat.get(c, {}).get(c2, float('nan')) != mat.get(c, {}).get(c2, float('nan'))
                           for c2 in criteria if c2 != c)]
        if constant:
            print(f"  NaN columns ({', '.join(c.upper() for c in constant)}): "
                  f"zero variance across 20 systems — correlation undefined. "
                  f"NC is always 0.5 (no activation access in synthetic SUTs); "
                  f"MCC is uniform when all faults are detected at the same rate.")

    if not args.no_figures:
        try:
            plot_fdr_heatmap(
                results.get("fault_type_analysis", {}),
                results.get("aggregate", {}),
            )
            logger.info(f"Figure saved to {FIGURES_DIR}")
        except ImportError:
            logger.warning("matplotlib not installed; skipping figures")

    print(f"\nResults saved to {RESULTS_DIR}/rq3/")


if __name__ == "__main__":
    main()

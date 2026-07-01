#!/usr/bin/env python3
"""
experiments/ablation_study.py
-------------------------------
Standalone entry point for the TrustScore ablation study.

Incrementally adds dimensions and measures the gain in AUC-ROC
(Table V in the paper). Delegates to RQ1Evaluator._run_ablation().

Usage:
  python experiments/ablation_study.py
  python experiments/ablation_study.py --data data/trab/trab_test.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from trustse.config import RESULTS_DIR
from trustse.evaluation.rq1_eval import RQ1Evaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--n-snippets", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data:
        parser.error("--data is required (e.g. data/trab/trab_test_clean.json). "
                     "Synthetic-data generation has been removed.")
    data_path = args.data

    ev = RQ1Evaluator(data_path=data_path)
    ev._load_data()
    ev._score_with_trustscore()
    import numpy as np
    labels = np.array([r.has_defect for r in ev._records], dtype=int)
    rows = ev._run_ablation(labels)

    print("\nTABLE V — TrustScore Ablation Study")
    print("=" * 60)
    print(f"{'Dimensions':<50} {'AUC-ROC':>8}")
    print("-" * 60)
    for row in rows:
        dims = " + ".join(row["dimensions"])
        print(f"[{row['n_dimensions']}D] {dims:<46} {row['auc_roc']:>8.3f}")

    out = RESULTS_DIR / "rq1" / "ablation_results.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()

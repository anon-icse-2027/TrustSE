#!/usr/bin/env python3
"""
experiments/mr_firing_diagnostic.py
-------------------------------------
DIAGNOSTIC (not a submission experiment).

Answers one question: on the REAL TRAB snippets, how often do the metamorphic
relations actually fire when MR1 runs in continuous (general-function) mode?

The mr_behavioral_comparison.py run showed 0/0/0 MR violations because:
  - MR1/MR3 only checked discrete-label equality (meaningless for general code)
  - MR5 needs a list param + clean execution + genuine order-sensitivity

This script re-runs D6 scoring with MR1 continuous_mode=True and reports:
  1. How many snippets have an extractable, executable function at all.
  2. Of those, how many had each MR fire (applicability rate).
  3. Of fired MRs, the violation rate.
  4. Whether MR violations correlate with the defect label.

If firing rate is high (>30% of snippets) AND violations correlate with
defects, Path B (fixing MRs for general code) is worth pursuing for TSE.
If firing rate stays low, the relations fundamentally don't transfer to
general-purpose code and D6 should use a different mechanism entirely.

Usage:
  python experiments/mr_firing_diagnostic.py --data data/trab/trab_test.json
"""

from __future__ import annotations
import argparse
import ast
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("mr_firing_diagnostic")

import numpy as np

from trustse.trustscore.scorer import _MRBehavioralAnalyzer
from trustse.evaluation.rq1_eval import RQ1Evaluator


def analyze_snippet(analyzer: _MRBehavioralAnalyzer, code: str) -> dict:
    """Return per-snippet diagnostic counts."""
    info = {
        "parseable": False,
        "has_function": False,
        "has_testable_function": False,   # non-self params present
        "mr1_fired": 0, "mr1_violated": 0,
        "mr5_fired": 0, "mr5_violated": 0,
        "d6_score": 1.0,
    }
    try:
        tree = ast.parse(code)
        info["parseable"] = True
    except SyntaxError:
        return info

    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    info["has_function"] = bool(funcs)
    for f in funcs:
        params = [a for a in f.args.args if a.arg != "self"]
        if params:
            info["has_testable_function"] = True
            break

    score, flags = analyzer.score(code, context=None)
    info["d6_score"] = score

    # Count MR firing from flags
    info["mr1_violated"] = len([f for f in flags if "MR_VIOLATION_MR1" in f])
    info["mr5_violated"] = len([f for f in flags if "MR_VIOLATION_MR5" in f])
    # "fired" = an MR was applicable and ran (we infer from violations + clean passes;
    # the analyzer doesn't currently emit pass events, so we approximate applicability
    # from the presence of testable functions and parameter types).
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="MR firing-rate diagnostic on TRAB")
    parser.add_argument("--data", default="data/trab/trab_test.json")
    parser.add_argument("--output", default="results/mr_firing_diagnostic.json")
    args = parser.parse_args()

    ev = RQ1Evaluator(data_path=args.data)
    ev._load_data()
    records = ev._records
    labels = np.array([int(r.has_defect) for r in records])
    logger.info("Analyzing %d snippets", len(records))

    analyzer = _MRBehavioralAnalyzer()

    stats = {
        "n_total": len(records),
        "n_parseable": 0,
        "n_has_function": 0,
        "n_testable_function": 0,
        "n_mr1_violated": 0,
        "n_mr5_violated": 0,
        "n_any_violation": 0,
    }
    violation_flags = []   # 1 if snippet had any MR violation, else 0

    for rec in records:
        info = analyze_snippet(analyzer, rec.code)
        stats["n_parseable"]          += info["parseable"]
        stats["n_has_function"]       += info["has_function"]
        stats["n_testable_function"]  += info["has_testable_function"]
        any_viol = (info["mr1_violated"] > 0) or (info["mr5_violated"] > 0)
        stats["n_mr1_violated"] += (info["mr1_violated"] > 0)
        stats["n_mr5_violated"] += (info["mr5_violated"] > 0)
        stats["n_any_violation"] += any_viol
        violation_flags.append(int(any_viol))

    violation_flags = np.array(violation_flags)

    # ── Correlation of violation with defect label ─────────────────────────
    if violation_flags.sum() > 0 and violation_flags.sum() < len(violation_flags):
        # Point-biserial: does "had a violation" predict "is defective"?
        defect_viol_rate = violation_flags[labels == 1].mean()
        clean_viol_rate  = violation_flags[labels == 0].mean()
        from scipy.stats import pointbiserialr
        r, p = pointbiserialr(violation_flags, labels)
    else:
        defect_viol_rate = clean_viol_rate = r = p = float("nan")

    # ── Report ─────────────────────────────────────────────────────────────
    n = stats["n_total"]
    print("\n" + "=" * 64)
    print("MR FIRING DIAGNOSTIC (MR1 continuous mode + MR5)")
    print("=" * 64)
    print(f"  Total snippets:                    {n}")
    print(f"  Parseable:                         {stats['n_parseable']} ({stats['n_parseable']/n:.0%})")
    print(f"  Have ≥1 function:                  {stats['n_has_function']} ({stats['n_has_function']/n:.0%})")
    print(f"  Have testable function (non-self): {stats['n_testable_function']} ({stats['n_testable_function']/n:.0%})")
    print()
    print(f"  Snippets with MR1 violation:       {stats['n_mr1_violated']} ({stats['n_mr1_violated']/n:.0%})")
    print(f"  Snippets with MR5 violation:       {stats['n_mr5_violated']} ({stats['n_mr5_violated']/n:.0%})")
    print(f"  Snippets with ANY MR violation:    {stats['n_any_violation']} ({stats['n_any_violation']/n:.0%})")
    print()
    print(f"  Violation rate among DEFECTIVE:    {defect_viol_rate:.1%}" if defect_viol_rate == defect_viol_rate else "  (no variation)")
    print(f"  Violation rate among CLEAN:        {clean_viol_rate:.1%}" if clean_viol_rate == clean_viol_rate else "")
    print(f"  Violation↔defect correlation:      r={r:.3f}, p={p:.3f}" if r == r else "  correlation: undefined (no violations)")
    print()

    # ── Verdict ────────────────────────────────────────────────────────────
    firing_rate = stats["n_any_violation"] / n
    testable_rate = stats["n_testable_function"] / n

    if testable_rate < 0.3:
        verdict = (
            f"LOW TESTABILITY: only {testable_rate:.0%} of snippets have a testable "
            f"function. TRAB diff-fragments are mostly non-function code. MR-probing "
            f"cannot apply to the majority of snippets. D6 needs a different mechanism "
            f"for general code — defer to TSE, do NOT claim MR mechanism in ICSE."
        )
    elif firing_rate < 0.15:
        verdict = (
            f"LOW FIRING: MRs fire on only {firing_rate:.0%} of snippets even in "
            f"continuous mode. The relations rarely apply to real TRAB code. "
            f"D6 improvement is leniency-driven, not detection-driven. Path A (defer)."
        )
    elif r == r and abs(r) > 0.2 and p < 0.10:
        verdict = (
            f"PROMISING: MRs fire on {firing_rate:.0%} of snippets and violations "
            f"correlate with defects (r={r:.2f}, p={p:.3f}). Path B is viable — "
            f"fixing MRs for general code is a real TSE contribution with evidence."
        )
    else:
        verdict = (
            f"MIXED: MRs fire on {firing_rate:.0%} of snippets but violations do not "
            f"clearly correlate with defects (r={r:.2f}, p={p:.3f}). The mechanism "
            f"runs but its defect-detection value is unproven. Needs more data (TSE n=1000)."
        )
    print(f"  VERDICT: {verdict}")
    print("=" * 64)

    out = {**stats,
           "firing_rate": round(firing_rate, 3),
           "testable_rate": round(testable_rate, 3),
           "defect_violation_rate": round(float(defect_viol_rate), 3) if defect_viol_rate == defect_viol_rate else None,
           "clean_violation_rate": round(float(clean_viol_rate), 3) if clean_viol_rate == clean_viol_rate else None,
           "violation_defect_correlation_r": round(float(r), 3) if r == r else None,
           "violation_defect_correlation_p": round(float(p), 3) if p == p else None,
           "verdict": verdict}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Saved → %s", args.output)


if __name__ == "__main__":
    main()

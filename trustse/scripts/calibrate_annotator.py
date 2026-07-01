#!/usr/bin/env python3
"""
scripts/calibrate_annotator.py
--------------------------------
Compares Haiku 4.5 vs Sonnet 4.6 annotation quality on a sample of snippets.

Two modes depending on available data:

  ACCURACY MODE  (preferred)
    Requires snippets with confirmed ground-truth labels from CI data
    (test_failures >= 3 → defective; test_failures == 0 and ci_passed → clean).
    Reports accuracy vs ground truth + inter-model Cohen's κ.

  AGREEMENT MODE  (fallback, used when CI data is absent)
    Uses any snippets regardless of CI status.
    Cannot measure accuracy vs ground truth, but measures inter-model
    agreement (κ). High κ (≥ 0.75) means Haiku is reliable; low κ means
    the models disagree and Sonnet's more reliable judgement is worth the extra cost.

Usage:
  python scripts/calibrate_annotator.py --data data/trab/trab_raw.json --n 50
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.WARNING)

MODELS = {
    "haiku":  "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-4-6",
}

BATCH_PRICES = {          # per million tokens, batch rate (50% off standard)
    "haiku":  {"input": 0.50,  "output": 2.50},
    "sonnet": {"input": 1.50,  "output": 7.50},
}

INPUT_TOKENS_PER_SNIPPET  = 430
OUTPUT_TOKENS_PER_SNIPPET = 75


def annotate_with_model(
    snippets: List[Dict], model_key: str, api_key: str
) -> List[Tuple[Optional[bool], float, Optional[str]]]:
    from trustse.dataset.trab_dataset import TRABAnnotator
    ann = TRABAnnotator()
    model = MODELS[model_key]
    results = []
    for i, s in enumerate(snippets):
        has_defect, conf, dtype = ann.annotate_llm(
            s["code"],
            s.get("intent") or s.get("commit_message", "")[:100],
            anthropic_key=api_key,
            model=model,
        )
        results.append((has_defect, conf, dtype))
        print(f"\r  {model_key}: {i+1}/{len(snippets)}", end="", flush=True)
        time.sleep(0.35)   # stay under rate limits
    print()
    return results


def cohens_kappa(a: List[int], b: List[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    p_o = sum(x == y for x, y in zip(a, b)) / n
    p_a1 = sum(a) / n
    p_b1 = sum(b) / n
    p_e = p_a1 * p_b1 + (1 - p_a1) * (1 - p_b1)
    return (p_o - p_e) / (1 - p_e) if p_e != 1.0 else 1.0


def cost_estimate(n: int, model_key: str) -> float:
    p = BATCH_PRICES[model_key]
    return (n * INPUT_TOKENS_PER_SNIPPET / 1_000_000 * p["input"]
          + n * OUTPUT_TOKENS_PER_SNIPPET / 1_000_000 * p["output"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   required=True)
    parser.add_argument("--n",      type=int, default=50)
    parser.add_argument("--output", default="results/calibration.json")
    args = parser.parse_args()

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set"); sys.exit(1)

    with open(args.data) as f:
        raw = json.load(f)

    # trab_raw.json may be a bare list or a {metadata, snippets} dict
    if isinstance(raw, dict) and "snippets" in raw:
        raw = raw["snippets"]

    # ── Try accuracy mode first ────────────────────────────────────────────
    confirmed = [
        s for s in raw
        if s.get("test_failures", 0) >= 3
        or (s.get("test_failures", 0) == 0 and s.get("ci_passed", False))
    ]

    if confirmed:
        mode = "accuracy"
        sample = confirmed[:args.n]
        ground_truth = [s.get("test_failures", 0) >= 3 for s in sample]
        print(f"\n  Mode: ACCURACY (CI-confirmed labels available)")
        print(f"  Confirmed snippets: {len(confirmed)}  →  using {len(sample)}")
        print(f"  Ground-truth defect rate: {sum(ground_truth)/len(ground_truth):.0%}")
    else:
        mode = "agreement"
        sample = raw[:args.n]
        ground_truth = []
        print(f"\n  Mode: AGREEMENT (no CI labels in trab_raw.json)")
        print(f"  This is normal when CI status hasn't been fetched yet.")
        print(f"  Re-collect with the updated collector to get CI data.")
        print(f"  Using {len(sample)} snippets for inter-model agreement only.")

    if not sample:
        print("ERROR: trab_raw.json is empty or has no usable snippets.")
        sys.exit(1)

    print()

    # ── Annotate ───────────────────────────────────────────────────────────
    print("  Annotating with Haiku 4.5...")
    haiku_results  = annotate_with_model(sample, "haiku",  api_key)
    print("  Annotating with Sonnet 4.6...")
    sonnet_results = annotate_with_model(sample, "sonnet", api_key)

    # ── Filter to snippets where both models answered ──────────────────────
    h_raw = [r[0] for r in haiku_results]
    s_raw = [r[0] for r in sonnet_results]

    if mode == "accuracy":
        triples = [(h, s, g) for h, s, g in zip(h_raw, s_raw, ground_truth)
                   if h is not None and s is not None]
        h_preds = [int(t[0]) for t in triples]
        s_preds = [int(t[1]) for t in triples]
        gt      = [int(t[2]) for t in triples]
    else:
        pairs = [(h, s) for h, s in zip(h_raw, s_raw)
                 if h is not None and s is not None]
        h_preds = [int(p[0]) for p in pairs]
        s_preds = [int(p[1]) for p in pairs]
        gt = []

    n_valid = len(h_preds)
    if n_valid == 0:
        print("ERROR: no valid annotations returned by either model.")
        sys.exit(1)

    # ── Metrics ────────────────────────────────────────────────────────────
    kappa = cohens_kappa(h_preds, s_preds)
    agree = sum(h == s for h, s in zip(h_preds, s_preds)) / n_valid

    h_acc = sum(p == g for p, g in zip(h_preds, gt)) / n_valid if gt else None
    s_acc = sum(p == g for p, g in zip(s_preds, gt)) / n_valid if gt else None

    disagreements = [
        {
            "idx": i,
            "haiku": bool(h_preds[i]),
            "sonnet": bool(s_preds[i]),
            "ground_truth": bool(gt[i]) if gt else None,
            "code_preview": sample[i]["code"][:80].replace("\n", " "),
        }
        for i in range(n_valid) if h_preds[i] != s_preds[i]
    ]

    sonnet_wins = sum(1 for d in disagreements
                      if d["ground_truth"] is not None and d["sonnet"] == d["ground_truth"])
    haiku_wins  = sum(1 for d in disagreements
                      if d["ground_truth"] is not None and d["haiku"] == d["ground_truth"])

    cost_h = cost_estimate(500, "haiku")
    cost_s = cost_estimate(500, "sonnet")

    # ── Recommendation ─────────────────────────────────────────────────────
    if mode == "accuracy" and h_acc is not None and s_acc is not None:
        acc_gap = s_acc - h_acc
        if acc_gap >= 0.05:
            rec = f"SONNET  (Sonnet is {acc_gap:.0%} more accurate; worth ${cost_s - cost_h:.2f} extra)"
        elif acc_gap >= 0.02:
            rec = "SONNET  (small accuracy gain + ICSE credibility)"
        else:
            rec = "HAIKU   (accuracy gap < 2%; Haiku adequate for this corpus)"
    else:
        # Agreement-mode recommendation
        if kappa >= 0.80:
            rec = f"HAIKU   (κ={kappa:.3f} ≥ 0.80 — models agree strongly; Haiku is reliable)"
        elif kappa >= 0.60:
            rec = f"SONNET  (κ={kappa:.3f} moderate agreement — use Sonnet to reduce annotation noise)"
        else:
            rec = f"SONNET  (κ={kappa:.3f} low agreement — Sonnet strongly recommended)"

    # ── Print report ───────────────────────────────────────────────────────
    print()
    print("=" * 62)
    print("  ANNOTATION CALIBRATION REPORT")
    print("=" * 62)
    print(f"  Mode            : {mode.upper()}")
    print(f"  Snippets used   : {n_valid}")
    if gt:
        print(f"  Defect rate     : {sum(gt)/len(gt):.0%}")
    print()
    print(f"  {'Metric':<38} {'Haiku':>8}  {'Sonnet':>8}")
    print(f"  {'-'*58}")
    if h_acc is not None:
        print(f"  {'Accuracy vs ground truth':<38} {h_acc:>8.1%}  {s_acc:>8.1%}")
    print(f"  {'Inter-model agreement':<38} {agree:>8.1%}  {agree:>8.1%}")
    print(f"  {'Cohen κ (Haiku vs Sonnet)':<38} {kappa:>8.3f}  {kappa:>8.3f}")
    print(f"  {'Disagreements':<38} {len(disagreements):>8}  {'/ '+str(n_valid):>8}")
    print(f"  {'Cost — 500 snippets batch':<38} ${cost_h:>7.2f}  ${cost_s:>7.2f}")
    print(f"  {'Extra cost for Sonnet':<38} {'':>8}  ${cost_s - cost_h:>7.2f}")
    print()
    if disagreements and gt:
        print(f"  On {len(disagreements)} disagreements:")
        print(f"    Haiku correct  : {haiku_wins}")
        print(f"    Sonnet correct : {sonnet_wins}")
        print()
    if mode == "agreement":
        print("  NOTE: Accuracy vs ground truth unavailable (no CI data).")
        print("  Re-collect with: python scripts/collect_trab_dataset.py")
        print("  The updated collector now fetches GitHub Checks API data.")
        print()
    print(f"  Recommendation  : {rec}")
    print("=" * 62)

    # ── Save ───────────────────────────────────────────────────────────────
    result = {
        "mode": mode,
        "n_snippets": n_valid,
        "haiku_accuracy":  round(h_acc, 4) if h_acc is not None else None,
        "sonnet_accuracy": round(s_acc, 4) if s_acc is not None else None,
        "agreement":       round(agree, 4),
        "cohens_kappa":    round(kappa, 4),
        "disagreements_count": len(disagreements),
        "sonnet_wins": sonnet_wins,
        "haiku_wins":  haiku_wins,
        "cost_haiku_500_batch":  round(cost_h, 2),
        "cost_sonnet_500_batch": round(cost_s, 2),
        "recommendation": rec,
        "disagreement_detail": disagreements[:10],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved → {args.output}")


if __name__ == "__main__":
    main()

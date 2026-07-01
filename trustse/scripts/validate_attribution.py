#!/usr/bin/env python3
"""
scripts/validate_attribution.py
================================
Validates the AI-attribution premise of the TRAB benchmark (reviewer
objection #3) and the realism of the data (synthetic-vs-real check).

It does three things:

  1. REALISM CHECK — flags whether the dataset looks like real GitHub data
     or synthetic fixtures (fake repos like "clean_repo_0", fake hashes like
     "abc000000", seeded-defect intents). A paper claiming "real AI-attributed
     code" cannot rest on synthetic fixtures, so this check runs first and
     loudly.

  2. STRATIFIED SAMPLE — draws a reproducible stratified sample (by defect
     status and AI tool) for human verification of attribution precision,
     and writes a CSV the annotator fills in.

  3. PRECISION + CI — once the human labels are filled in, computes
     attribution precision with a Wilson 95% confidence interval.

Usage
-----
  # Step 1+2: inspect realism and generate the annotation sheet
  python scripts/validate_attribution.py make-sheet \
      --data data/trab/trab_test.json \
      --n 60 \
      --out attribution_sample.csv

  # (human fills the 'is_actually_ai' column in attribution_sample.csv:
  #   1 = yes, attributed code is AI-generated
  #   0 = no, it is not / cannot tell it is
  #   leave blank = skipped)

  # Step 3: compute precision once the sheet is filled
  python scripts/validate_attribution.py score \
      --sheet attribution_sample.csv

Determinism: stratified sampling uses seed 42.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42

# Markers that indicate a record is a SYNTHETIC fixture, not real GitHub data.
SYNTHETIC_REPO_PREFIXES = ("clean_repo", "defect_repo", "synthetic", "test_repo", "fixture")
SYNTHETIC_HASH_PREFIXES = ("abc", "def", "000", "deadbeef", "cafe")
SYNTHETIC_INTENT_MARKERS = ("seeded defect", "synthetic", "generated fixture", "test fixture")


# ─────────────────────────────────────────────────────────────────────────────
# Data loading (schema-tolerant)
# ─────────────────────────────────────────────────────────────────────────────
def load_records(path: str) -> list[dict]:
    raw = json.load(open(path))
    if isinstance(raw, dict):
        # find the list of snippet dicts
        for v in raw.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
        raise ValueError(f"No list of records found in {path}")
    if isinstance(raw, list):
        return raw
    raise ValueError(f"Unexpected JSON top-level type in {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Realism check
# ─────────────────────────────────────────────────────────────────────────────
def realism_report(records: list[dict]) -> dict:
    n = len(records)
    syn_repo = syn_hash = syn_intent = 0
    real_repo = 0
    for r in records:
        repo = str(r.get("repo", "")).lower()
        h = str(r.get("commit_hash", "")).lower()
        intent = str(r.get("intent", "")).lower()

        if any(repo.startswith(p) for p in SYNTHETIC_REPO_PREFIXES):
            syn_repo += 1
        elif "/" in repo and repo not in ("", "/"):
            real_repo += 1  # owner/name pattern = plausibly real

        if any(h.startswith(p) for p in SYNTHETIC_HASH_PREFIXES) or len(h) < 7:
            syn_hash += 1
        if any(m in intent for m in SYNTHETIC_INTENT_MARKERS):
            syn_intent += 1

    looks_synthetic = (syn_repo > n * 0.5) or (syn_hash > n * 0.5) or (syn_intent > n * 0.3)
    return {
        "n": n,
        "synthetic_repo_names": syn_repo,
        "real_repo_names": real_repo,
        "synthetic_commit_hashes": syn_hash,
        "seeded_defect_intents": syn_intent,
        "looks_synthetic": looks_synthetic,
    }


def print_realism(rep: dict) -> None:
    print("=" * 70)
    print("REALISM CHECK")
    print("=" * 70)
    print(f"  Records:                      {rep['n']}")
    print(f"  Real-looking repos (owner/name): {rep['real_repo_names']}")
    print(f"  Synthetic repo names:         {rep['synthetic_repo_names']}  "
          f"(e.g. 'clean_repo_0')")
    print(f"  Synthetic/short commit hashes:{rep['synthetic_commit_hashes']}  "
          f"(e.g. 'abc000000')")
    print(f"  Seeded-defect intents:        {rep['seeded_defect_intents']}")
    print()
    if rep["looks_synthetic"]:
        print("  \u26a0  VERDICT: this dataset looks SYNTHETIC, not real GitHub data.")
        print("     Attribution precision is MEANINGLESS on synthetic fixtures —")
        print("     there are no real commits to attribute. If the paper's results")
        print("     were computed on this file, reviewer objection #3 is fatal:")
        print("     the 'AI-attributed real code' premise does not hold.")
        print()
        print("     ACTION: locate the REAL collected TRAB dataset and re-run this")
        print("     check on it. If no real dataset exists, the benchmark must be")
        print("     collected before the paper can claim real AI-generated code.")
    else:
        print("  \u2713  VERDICT: dataset has real-looking provenance. Proceed to")
        print("     attribution sampling below.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Stratified sample → annotation sheet
# ─────────────────────────────────────────────────────────────────────────────
def make_sheet(records: list[dict], n: int, out: str) -> None:
    rng = random.Random(SEED)

    # Stratify by (has_defect, ai_tool) so the sample spans the space.
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        key = (bool(r.get("has_defect")), str(r.get("ai_tool") or "unknown"))
        strata[key].append(r)

    # Proportional allocation, at least 1 per non-empty stratum.
    total = len(records)
    sample: list[dict] = []
    for key, items in strata.items():
        share = max(1, round(n * len(items) / total))
        rng.shuffle(items)
        sample.extend(items[:share])
    rng.shuffle(sample)
    sample = sample[:n]

    fields = [
        "snippet_id", "repo", "commit_hash", "ai_tool",
        "attribution_signal",          # WHY the pipeline flagged it (for the annotator)
        "intent_first_line",
        "code_preview",
        "is_actually_ai",              # ← HUMAN FILLS: 1 / 0 / blank
        "annotator_notes",
    ]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sample:
            code = str(r.get("code", ""))
            w.writerow({
                "snippet_id": r.get("snippet_id", ""),
                "repo": r.get("repo", ""),
                "commit_hash": r.get("commit_hash", ""),
                "ai_tool": r.get("ai_tool") or "",
                "attribution_signal": _infer_signal(r),
                "intent_first_line": str(r.get("intent", "")).splitlines()[0][:120] if r.get("intent") else "",
                "code_preview": code[:160].replace("\n", " | "),
                "is_actually_ai": "",
                "annotator_notes": "",
            })

    print(f"Wrote {len(sample)} rows to {out}")
    print()
    print("NEXT: open the CSV and, for each row, inspect the snippet at")
    print("  https://github.com/<repo>/commit/<commit_hash>")
    print("Fill 'is_actually_ai':")
    print("  1 = the attributed code is AI-generated (signal is correct)")
    print("  0 = it is not, or you cannot confirm it is")
    print("  (blank = skip)")
    print()
    print("Then run:  python scripts/validate_attribution.py score --sheet", out)


def _infer_signal(r: dict) -> str:
    """Best-effort reconstruction of why this was flagged AI (for the annotator)."""
    tool = str(r.get("ai_tool") or "").lower()
    intent = str(r.get("intent") or "").lower()
    if "copilot" in tool:
        return "commit co-author / keyword: copilot"
    if "cursor" in tool:
        return "commit keyword/emoji: cursor"
    if "chatgpt" in tool or "gpt" in tool:
        return "commit keyword: chatgpt"
    if tool and tool != "unknown":
        return f"commit keyword: {tool}"
    if "ai-generated" in intent:
        return "intent field marked AI-generated"
    return "(unknown — reconstruct from commit message)"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Precision + Wilson CI
# ─────────────────────────────────────────────────────────────────────────────
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval — correct for proportions, unlike normal approx."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def score_sheet(sheet: str, graded_path: str | None = None) -> None:
    rows = list(csv.DictReader(open(sheet, encoding="utf-8")))
    labelled = [r for r in rows if str(r.get("is_actually_ai", "")).strip() in ("0", "1")]
    yes = sum(1 for r in labelled if r["is_actually_ai"].strip() == "1")
    n = len(labelled)
    skipped = len(rows) - n

    print("=" * 70)
    print("ATTRIBUTION PRECISION")
    print("=" * 70)
    print(f"  Sheet:            {sheet}")
    print(f"  Rows total:       {len(rows)}")
    print(f"  Annotated:        {n}   (skipped: {skipped})")
    if n == 0:
        print("\n  No rows annotated yet. Fill the 'is_actually_ai' column first.")
        return
    p = yes / n
    lo, hi = wilson_ci(yes, n)
    print(f"  Confirmed AI:     {yes}/{n}")
    print()
    print(f"  TIER-B PRECISION: {p:.3f}   (95% Wilson CI: [{lo:.3f}, {hi:.3f}])")
    print()
    print("  NOTE: this is the precision of the KEYWORD-ONLY signal in isolation.")
    print("  It is NOT the dataset's overall AI-provenance rate. The keyword")
    print("  signal is expected to be weak (it catches commits that *mention*")
    print("  an AI tool, not only commits the AI *wrote*). The provenance claim")
    print("  rests on the COMBINED two-tier result (trailer-confirmed Tier A +")
    print("  manually-confirmed Tier B). Pass --graded to see the real number.")
    print()
    # Interpretation of the Tier-B signal specifically (not the whole dataset)
    if hi < 0.7:
        print("  \u2192 The keyword-only signal is unreliable on its own. The right")
        print("    response is NOT to discard the dataset, but to KEEP the")
        print("    manually-confirmed Tier-B snippets, DROP the false positives,")
        print("    and report the cleaned, provenance-verified set.")
    elif lo >= 0.8:
        print("  \u2192 The keyword signal is strong here. Both tiers reinforce the")
        print("    provenance claim.")
    else:
        print("  \u2192 The keyword signal is moderate. Keep confirmed Tier-B snippets,")
        print("    drop false positives, report the cleaned set + this CI honestly.")
    print()
    # Per-tool breakdown (which signal is reliable?)
    by_tool: dict[str, list[int]] = defaultdict(list)
    for r in labelled:
        by_tool[r.get("ai_tool") or "unknown"].append(1 if r["is_actually_ai"].strip() == "1" else 0)
    print("  By attribution signal (keyword label):")
    for tool, vals in sorted(by_tool.items()):
        k, m = sum(vals), len(vals)
        print(f"    {tool:12s}  {k}/{m}  precision={k/m:.2f}")
    print("  (Note: the keyword label can be wrong even when the snippet IS")
    print("   AI-authored \u2014 e.g. a Claude Code commit mislabeled 'copilot'.)")

    # ── Optional: compute the REAL combined provenance from the grading ──
    if graded_path:
        _report_combined(graded_path, labelled)


def _report_combined(graded_path: str, tierb_labelled: list[dict]) -> None:
    """Compute the true two-tier provenance number using the full grading."""
    try:
        graded = list(csv.DictReader(open(graded_path, encoding="utf-8")))
    except FileNotFoundError:
        print(f"\n  (could not open {graded_path} for combined report)")
        return
    tier_a = sum(1 for g in graded if g.get("grade") == "A_high_confidence")
    unresolved = sum(1 for g in graded if g.get("grade") == "not_found")
    total = len(graded)
    tierb_true = sum(1 for r in tierb_labelled
                     if str(r.get("is_actually_ai", "")).strip() == "1")
    tierb_false = sum(1 for r in tierb_labelled
                      if str(r.get("is_actually_ai", "")).strip() == "0")
    verified = tier_a + tierb_true

    print()
    print("=" * 70)
    print("COMBINED TWO-TIER PROVENANCE  (the number to report in the paper)")
    print("=" * 70)
    print(f"  Tier A (programmatic co-author trailer):  {tier_a}")
    print(f"  Tier B (keyword, manually confirmed AI):  {tierb_true}")
    print(f"  Tier B (keyword, false positive):         {tierb_false}")
    print(f"  Unresolved (404, unverifiable):           {unresolved}")
    print(f"  {'-'*52}")
    print(f"  VERIFIED AI-GENERATED:  {verified}/{total} = {verified/total:.1%}")
    if total:
        print(f"  Contamination removed:  {tierb_false}/{total} = {tierb_false/total:.1%}")
    print()
    if total and verified / total >= 0.8:
        print("  \u2713 \u2265 80% of the dataset is provenance-verified AI code.")
        print("    This is a strong, evidence-grounded answer to objection #3.")
    print("  NEXT: build the clean set and re-run RQ1 on it:")
    print("    python scripts/build_clean_trab.py --data <trab.json> \\")
    print("        --graded <graded.csv> --tierb <completed_tierB.csv> \\")
    print("        --out <trab_clean.json>")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_make = sub.add_parser("make-sheet", help="realism check + generate annotation CSV")
    p_make.add_argument("--data", required=True, help="path to TRAB json")
    p_make.add_argument("--n", type=int, default=60, help="sample size (default 60)")
    p_make.add_argument("--out", default="attribution_sample.csv")

    p_score = sub.add_parser("score", help="compute precision from a filled sheet")
    p_score.add_argument("--sheet", required=True)
    p_score.add_argument("--graded", default=None,
                         help="optional: attribution_graded.csv to also report "
                              "the combined two-tier provenance number")

    p_check = sub.add_parser("check", help="realism check only (no sheet)")
    p_check.add_argument("--data", required=True)

    args = ap.parse_args()

    if args.cmd == "check":
        recs = load_records(args.data)
        print_realism(realism_report(recs))
        return 0

    if args.cmd == "make-sheet":
        recs = load_records(args.data)
        rep = realism_report(recs)
        print_realism(rep)
        if rep["looks_synthetic"]:
            print("Refusing to generate an attribution sheet on synthetic data —")
            print("it would not measure anything meaningful. Point --data at the")
            print("real collected TRAB dataset and re-run.")
            return 2
        make_sheet(recs, args.n, args.out)
        return 0

    if args.cmd == "score":
        score_sheet(args.sheet, args.graded)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

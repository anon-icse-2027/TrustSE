#!/usr/bin/env python3
"""
scripts/build_clean_trab.py
=============================
Builds the cleaned, provenance-verified TRAB dataset by removing the
keyword-only snippets that manual review confirmed are NOT AI-generated.

Inputs
------
  --data    : the original TRAB dataset (e.g. data/trab/trab_test.json),
              the file your experiments actually ran on.
  --graded  : attribution_graded.csv from grade_attribution_signal.py
              (all 299 snippets with grade = A_high_confidence /
              B_needs_manual_check / not_found).
  --tierb   : the COMPLETED attribution_graded_tierB.csv with the
              is_actually_ai column filled (1/0) by human review.

Output
------
  --out     : the cleaned dataset (default data/trab/trab_test_clean.json),
              containing only provenance-verified AI-generated snippets:
                - all Tier-A snippets (programmatic co-author trailer)
                - the Tier-B snippets manually confirmed as AI (is_actually_ai=1)
              and EXCLUDING:
                - Tier-B false positives (is_actually_ai=0)
                - unresolved snippets (404 / could not verify) -> see --keep-unresolved

  Also writes <out>_provenance.csv: a per-snippet provenance record
  (tier, signal, decision) for the paper's appendix / artifact.

Decisions are conservative: a snippet is kept only if its AI provenance is
established (trailer or confirmed), and dropped if it is a confirmed false
positive. Unresolved (404) snippets are DROPPED by default (provenance
could not be verified) but can be kept with --keep-unresolved if you prefer
to report them as a separate "unverified" stratum.

Usage
-----
  python scripts/build_clean_trab.py \
      --data   data/trab/trab_test.json \
      --graded attribution_graded.csv \
      --tierb  attribution_graded_tierB.csv \
      --out    data/trab/trab_test_clean.json
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path


def load_records(path: str) -> tuple[list[dict], str | None]:
    """Returns (records, container_key). container_key is set if the JSON
    is a dict wrapping the list, so we can write back in the same shape."""
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, list):
        return raw, None
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v, k
    raise ValueError(f"Could not find a record list in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--graded", required=True)
    ap.add_argument("--tierb", required=True)
    ap.add_argument("--out", default="data/trab/trab_test_clean.json")
    ap.add_argument("--keep-unresolved", action="store_true",
                    help="keep 404/unverified snippets (default: drop them)")
    args = ap.parse_args()

    for p in (args.data, args.graded, args.tierb):
        if not Path(p).exists():
            print(f"ERROR: {p} not found.")
            return 1

    # ── load grading (all 299) ────────────────────────────────────────────
    graded = {r["snippet_id"]: r for r in
              csv.DictReader(open(args.graded, encoding="utf-8"))}

    # ── load completed Tier-B human decisions ─────────────────────────────
    tierb = {r["snippet_id"]: r for r in
             csv.DictReader(open(args.tierb, encoding="utf-8"))}

    unfilled = [sid for sid, r in tierb.items()
                if str(r.get("is_actually_ai", "")).strip() not in ("0", "1")]
    if unfilled:
        print(f"ERROR: {len(unfilled)} Tier-B rows are not yet annotated:")
        print("  " + ", ".join(unfilled[:10]) + (" ..." if len(unfilled) > 10 else ""))
        print("Fill the is_actually_ai column (1/0) before building the clean set.")
        return 1

    # ── decide keep/drop per snippet, with provenance reason ──────────────
    def decision(sid: str) -> tuple[str, str, str]:
        """Returns (keep|drop, tier, reason)."""
        g = graded.get(sid)
        if g is None:
            return ("drop", "unknown", "not in grading file")
        grade = g["grade"]
        if grade == "A_high_confidence":
            return ("keep", "A", f"co-author trailer: {g.get('trailer','')}")
        if grade == "not_found":
            if args.keep_unresolved:
                return ("keep", "unresolved", "404 — provenance unverified (kept by flag)")
            return ("drop", "unresolved", "404 — provenance could not be verified")
        if grade == "B_needs_manual_check":
            v = str(tierb.get(sid, {}).get("is_actually_ai", "")).strip()
            note = tierb.get(sid, {}).get("annotator_notes", "")
            if v == "1":
                return ("keep", "B", f"manually confirmed AI-authored — {note}")
            return ("drop", "B", f"manual false positive — {note}")
        return ("drop", "unknown", f"unexpected grade {grade}")

    # ── load dataset and partition ────────────────────────────────────────
    records, container_key = load_records(args.data)

    kept, dropped, provenance = [], [], []
    for rec in records:
        sid = rec.get("snippet_id")
        keep, tier, reason = decision(sid)
        provenance.append({"snippet_id": sid, "decision": keep,
                           "tier": tier, "reason": reason})
        (kept if keep == "keep" else dropped).append(rec)

    # ── write clean dataset (same shape as input) ─────────────────────────
    out_path = args.out
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if container_key is not None:
        # preserve wrapper dict shape
        raw = json.load(open(args.data, encoding="utf-8"))
        raw[container_key] = kept
        json.dump(raw, open(out_path, "w", encoding="utf-8"), indent=2)
    else:
        json.dump(kept, open(out_path, "w", encoding="utf-8"), indent=2)

    # ── write provenance record ───────────────────────────────────────────
    prov_path = out_path.rsplit(".", 1)[0] + "_provenance.csv"
    with open(prov_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["snippet_id", "decision", "tier", "reason"])
        w.writeheader()
        w.writerows(provenance)

    # ── summary ───────────────────────────────────────────────────────────
    n = len(records)
    n_keep = len(kept)
    n_drop = len(dropped)
    tier_a = sum(1 for p in provenance if p["tier"] == "A" and p["decision"] == "keep")
    tier_b_keep = sum(1 for p in provenance if p["tier"] == "B" and p["decision"] == "keep")
    tier_b_drop = sum(1 for p in provenance if p["tier"] == "B" and p["decision"] == "drop")
    unresolved = sum(1 for p in provenance if p["tier"] == "unresolved")

    print("=" * 64)
    print("CLEAN TRAB BUILD — SUMMARY")
    print("=" * 64)
    print(f"  Original snippets:                 {n}")
    print(f"  KEPT (verified AI-generated):      {n_keep}")
    print(f"    - Tier A (co-author trailer):    {tier_a}")
    print(f"    - Tier B (manually confirmed):   {tier_b_keep}")
    if args.keep_unresolved:
        print(f"    - Unresolved (kept by flag):     {unresolved}")
    print(f"  DROPPED:                           {n_drop}")
    print(f"    - Tier B false positives:        {tier_b_drop}")
    if not args.keep_unresolved:
        print(f"    - Unresolved (404):              {unresolved}")
    print()
    print(f"  Verified-AI rate: {n_keep}/{n} = {n_keep/n:.1%}")
    print()
    print(f"  Clean dataset  -> {out_path}")
    print(f"  Provenance log -> {prov_path}")
    print()
    print("  NEXT: re-run RQ1 on the clean set to confirm the")
    print("  anti-prediction finding holds on verified-AI code:")
    print(f"    python experiments/rq1_defect_prediction.py \\")
    print(f"        --data {out_path} \\")
    print(f"        --baselines results/rq1/baselines_clean.csv --seed 42")
    return 0


if __name__ == "__main__":
    sys.exit(main())

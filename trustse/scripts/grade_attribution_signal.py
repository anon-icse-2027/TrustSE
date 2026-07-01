#!/usr/bin/env python3
"""
scripts/grade_attribution_signal.py
=====================================
Grades the AI-provenance signal of each TRAB snippet by its RELIABILITY,
using factual commit metadata from the GitHub API — not a classifier.

This answers reviewer objection #3 ("attribution is an unvalidated heuristic")
by separating snippets into:

  TIER A — HIGH CONFIDENCE: the commit carries a *programmatic* AI co-author
           trailer, e.g. "Co-authored-by: GitHub Copilot <...>". This is an
           actual record that an AI tool produced the change, inserted by the
           tool itself — not an inference. These need no manual checking.

  TIER B — NEEDS MANUAL CHECK: the snippet was flagged only by a keyword in
           the commit message (e.g. "chatgpt") with no programmatic trailer.
           Keywords can be incidental ("fixed the bug chatgpt found"), so
           these are where false positives hide. Validate these by hand.

The output lets you report a two-tier result in the paper:
  "Of N snippets, A carried a programmatic AI co-author trailer
   (high-confidence provenance); the remaining B were flagged by commit
   keywords and manually verified at precision P."

This is STRONGER than any AI-code detector, because the co-author trailer is
a factual record of tool use, and it avoids the circularity of using an AI
model to validate AI output.

Requires:
  GITHUB_TOKEN  (read-only; github.com -> Settings -> Developer settings ->
                 Personal access tokens -> fine-grained, public-repo read)

Usage:
  export GITHUB_TOKEN=ghp_...        # macOS/Linux
  setx GITHUB_TOKEN ghp_...          # Windows (new shell after)

  python scripts/grade_attribution_signal.py \
      --data data/trab/trab_test.json \
      --out  attribution_graded.csv

  # then manually check ONLY the Tier-B rows:
  python scripts/annotate_attribution.py --sheet attribution_graded_tierB.csv
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("ERROR: this script needs 'requests'. Install: pip install requests")
    sys.exit(1)

# Trailers that are PROGRAMMATIC records of AI authorship (high confidence).
# These are inserted by the tool, not typed by a human describing their work.
HIGH_CONFIDENCE_TRAILERS = [
    "co-authored-by: github copilot",
    "co-authored-by: copilot",
    "co-authored-by: cursor",
    "co-authored-by: claude",
    "co-authored-by: chatgpt",
    "assisted-by: github copilot",
]

GITHUB_API = "https://api.github.com/repos/{repo}/commits/{sha}"


def load_records(path: str) -> list[dict]:
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        for v in raw.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
        raise ValueError(f"No record list found in {path}")
    if isinstance(raw, list):
        return raw
    raise ValueError(f"Unexpected JSON type in {path}")


def fetch_commit_message(repo: str, sha: str, token: str,
                         session: requests.Session) -> tuple[str | None, str]:
    """
    Returns (commit_message, status).
    status in {"ok", "not_found", "rate_limited", "error"}.
    """
    url = GITHUB_API.format(repo=repo, sha=sha)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        resp = session.get(url, headers=headers, timeout=20)
    except requests.RequestException as e:
        return None, f"error:{e.__class__.__name__}"

    if resp.status_code == 200:
        data = resp.json()
        msg = data.get("commit", {}).get("message", "")
        # GitHub also exposes co-authors via the message trailer; the message
        # is the authoritative place the trailer appears.
        return msg, "ok"
    if resp.status_code == 404:
        return None, "not_found"     # repo/commit deleted, made private, or rebased away
    if resp.status_code in (403, 429):
        # rate limit — caller should back off
        remaining = resp.headers.get("X-RateLimit-Remaining", "?")
        return None, f"rate_limited:remaining={remaining}"
    return None, f"http_{resp.status_code}"


def grade(records: list[dict], token: str, out: str, sleep: float) -> None:
    session = requests.Session()
    tier_a, tier_b, unresolved = [], [], []

    print(f"Grading {len(records)} snippets via GitHub API...")
    print("(Tier A = programmatic co-author trailer; Tier B = keyword only)\n")

    for i, r in enumerate(records, 1):
        repo = str(r.get("repo", ""))
        sha = str(r.get("commit_hash", ""))
        sid = r.get("snippet_id", f"row{i}")

        # Skip records whose repo isn't owner/name (can't query)
        if "/" not in repo:
            unresolved.append({**_row(r), "grade": "unqueryable", "trailer": ""})
            continue

        msg, status = fetch_commit_message(repo, sha, token, session)

        if status.startswith("rate_limited"):
            print(f"  [{i}] RATE LIMITED ({status}). Saving progress and stopping.")
            print(f"      GitHub resets hourly. Re-run later to continue.")
            break

        if status != "ok":
            unresolved.append({**_row(r), "grade": status, "trailer": ""})
            if i % 25 == 0:
                print(f"  [{i}/{len(records)}] ...")
            time.sleep(sleep)
            continue

        msg_lower = (msg or "").lower()
        matched = next((t for t in HIGH_CONFIDENCE_TRAILERS if t in msg_lower), None)

        if matched:
            tier_a.append({**_row(r), "grade": "A_high_confidence",
                           "trailer": matched})
        else:
            tier_b.append({**_row(r), "grade": "B_needs_manual_check",
                           "trailer": ""})

        if i % 25 == 0:
            print(f"  [{i}/{len(records)}]  TierA={len(tier_a)} "
                  f"TierB={len(tier_b)} unresolved={len(unresolved)}")
        time.sleep(sleep)   # be polite to the API

    # ── write outputs ─────────────────────────────────────────────────────
    all_rows = tier_a + tier_b + unresolved
    _write(out, all_rows)

    # separate Tier-B sheet ready for the manual annotator
    base = out.rsplit(".", 1)[0]
    tierb_path = f"{base}_tierB.csv"
    _write_annotation_sheet(tierb_path, tier_b)

    # ── summary ───────────────────────────────────────────────────────────
    n = len(records)
    resolved = len(tier_a) + len(tier_b)
    print("\n" + "=" * 66)
    print("SIGNAL GRADING SUMMARY")
    print("=" * 66)
    print(f"  Total snippets         : {n}")
    print(f"  Resolved via API       : {resolved}")
    print(f"  Tier A (high conf.)    : {len(tier_a)}"
          f"  ({100*len(tier_a)/max(1,resolved):.0f}% of resolved)")
    print(f"  Tier B (manual check)  : {len(tier_b)}"
          f"  ({100*len(tier_b)/max(1,resolved):.0f}% of resolved)")
    print(f"  Unresolved (404/error) : {len(unresolved)}")
    print()
    print(f"  Full grading      -> {out}")
    print(f"  Tier-B to check   -> {tierb_path}  ({len(tier_b)} rows)")
    print()
    if len(tier_b) == 0 and resolved > 0:
        print("  All resolved snippets carry a programmatic AI trailer.")
        print("  Attribution is high-confidence by construction — no manual")
        print("  annotation needed. Report the Tier-A fraction in the paper.")
    elif resolved > 0:
        print(f"  NEXT: manually verify only the {len(tier_b)} Tier-B rows:")
        print(f"    python scripts/annotate_attribution.py --sheet {tierb_path}")
    if unresolved:
        print(f"\n  NOTE: {len(unresolved)} commits could not be fetched (deleted,")
        print("  made private, rebased away, or network error). Report these as")
        print("  a data-availability limitation; they are not attribution failures.")


def _row(r: dict) -> dict:
    return {
        "snippet_id": r.get("snippet_id", ""),
        "repo": r.get("repo", ""),
        "commit_hash": r.get("commit_hash", ""),
        "ai_tool": r.get("ai_tool") or "",
    }


def _write(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields = ["snippet_id", "repo", "commit_hash", "ai_tool", "grade", "trailer"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _write_annotation_sheet(path: str, tier_b: list[dict]) -> None:
    """Write Tier-B rows in the format annotate_attribution.py expects."""
    if not tier_b:
        # still write an empty sheet with headers so the next step is clear
        fields = ["snippet_id", "repo", "commit_hash", "ai_tool",
                  "attribution_signal", "intent_first_line", "code_preview",
                  "is_actually_ai", "annotator_notes"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
        return
    fields = ["snippet_id", "repo", "commit_hash", "ai_tool",
              "attribution_signal", "intent_first_line", "code_preview",
              "is_actually_ai", "annotator_notes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in tier_b:
            w.writerow({
                "snippet_id": r["snippet_id"],
                "repo": r["repo"],
                "commit_hash": r["commit_hash"],
                "ai_tool": r["ai_tool"],
                "attribution_signal": "keyword in commit message (no trailer)",
                "intent_first_line": "",
                "code_preview": "",
                "is_actually_ai": "",
                "annotator_notes": "",
            })


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to TRAB json")
    ap.add_argument("--out", default="attribution_graded.csv")
    ap.add_argument("--sleep", type=float, default=0.8,
                    help="seconds between API calls (default 0.8; raise if rate-limited)")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print("ERROR: GITHUB_TOKEN not set.")
        print("  Create a read-only token at github.com -> Settings ->")
        print("  Developer settings -> Personal access tokens.")
        print("  Then:  export GITHUB_TOKEN=ghp_...   (Windows: setx GITHUB_TOKEN ghp_...)")
        return 1

    if not Path(args.data).exists():
        print(f"ERROR: {args.data} not found.")
        return 1

    records = load_records(args.data)
    grade(records, token, args.out, args.sleep)
    return 0


if __name__ == "__main__":
    sys.exit(main())

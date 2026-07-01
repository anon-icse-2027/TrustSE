#!/usr/bin/env python3
"""
scripts/annotate_attribution.py
---------------------------------
Interactive helper for filling in the attribution_sample.csv sheet.
Opens each unannotated commit in your browser, prompts for 1/0/s(skip),
and saves your answer immediately so you can stop and resume at any time.

Usage:
    python scripts/annotate_attribution.py --sheet attribution_sample.csv

Controls at each prompt:
    1        → is_actually_ai = 1  (yes, this is AI-generated code)
    0        → is_actually_ai = 0  (no, or cannot confirm)
    s        → skip this row (leave blank, come back later)
    n <text> → add a note then decide (prompts again for 1/0/s)
    q        → quit and save progress

Progress is saved after EVERY answer, so Ctrl-C is also safe.
"""
from __future__ import annotations
import argparse
import csv
import sys
import webbrowser
from pathlib import Path


def load(path: str) -> tuple[list[dict], list[str]]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    fields = list(rows[0].keys()) if rows else []
    return rows, fields


def save(path: str, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def annotate(sheet: str) -> None:
    rows, fields = load(sheet)
    total = len(rows)
    todo = [i for i, r in enumerate(rows)
            if str(r.get("is_actually_ai", "")).strip() not in ("0", "1")]

    if not todo:
        print("All rows already annotated. Run:")
        print(f"  python scripts/validate_attribution.py score --sheet {sheet}")
        return

    done_before = total - len(todo)
    print(f"\nAttribution annotation — {sheet}")
    print(f"  Total rows  : {total}")
    print(f"  Already done: {done_before}")
    print(f"  Remaining   : {len(todo)}")
    print()
    print("Controls: 1=AI-generated  0=not/unsure  s=skip  q=quit")
    print("          n <note text> = add a note (then re-prompt for 1/0/s)")
    print()

    for pos, idx in enumerate(todo, 1):
        r = rows[idx]
        repo        = r.get("repo", "")
        commit_hash = r.get("commit_hash", "")
        ai_tool     = r.get("ai_tool", "")
        signal      = r.get("attribution_signal", "")
        intent      = r.get("intent_first_line", "")
        preview     = r.get("code_preview", "")
        url         = f"https://github.com/{repo}/commit/{commit_hash}"

        print(f"─── [{pos}/{len(todo)}]  snippet {r.get('snippet_id','')}  ({'done' if done_before else 'starting'})")
        print(f"  Repo   : {repo}")
        print(f"  Commit : {commit_hash[:12]}...")
        print(f"  Tool   : {ai_tool}")
        print(f"  Signal : {signal}")
        print(f"  Intent : {intent[:100]}")
        print(f"  Code ↓ : {preview[:120]}")
        print(f"  URL    : {url}")
        print()

        # open in browser automatically
        try:
            webbrowser.open(url)
        except Exception:
            print("  (could not open browser — visit the URL above manually)")

        # input loop
        while True:
            try:
                raw = input("  Your answer [1 / 0 / s / q]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n\nInterrupted — saving progress...")
                save(sheet, rows, fields)
                return

            if raw == "q":
                save(sheet, rows, fields)
                annotated = sum(1 for rr in rows
                                if str(rr.get("is_actually_ai","")).strip() in ("0","1"))
                print(f"\nSaved. Progress: {annotated}/{total} annotated.")
                print(f"Resume anytime with: python scripts/annotate_attribution.py --sheet {sheet}")
                return

            if raw == "s":
                print("  Skipped.\n")
                break

            if raw.startswith("n "):
                note = raw[2:].strip()
                rows[idx]["annotator_notes"] = note
                print(f"  Note saved: {note}")
                continue   # re-prompt for 1/0/s

            if raw in ("1", "0"):
                rows[idx]["is_actually_ai"] = raw
                save(sheet, rows, fields)   # save immediately
                label = "✓ AI-generated" if raw == "1" else "✗ Not AI / unsure"
                print(f"  Recorded: {label}\n")
                break

            print("  Please enter 1, 0, s, or q.")

    # all done
    save(sheet, rows, fields)
    annotated = sum(1 for r in rows
                    if str(r.get("is_actually_ai","")).strip() in ("0","1"))
    print(f"\nAnnotation complete! {annotated}/{total} rows labelled.")
    print(f"\nNow compute precision:")
    print(f"  python scripts/validate_attribution.py score --sheet {sheet}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True,
                    help="path to the attribution_sample.csv from make-sheet")
    args = ap.parse_args()

    if not Path(args.sheet).exists():
        print(f"ERROR: {args.sheet} not found.")
        print("Generate it first:")
        print("  python scripts/validate_attribution.py make-sheet \\")
        print("      --data data/trab/trab_test.json --n 60 --out attribution_sample.csv")
        return 1

    annotate(args.sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())

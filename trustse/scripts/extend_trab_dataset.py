#!/usr/bin/env python3
"""
scripts/extend_trab_dataset.py
--------------------------------
Collect additional commits and merge with an existing TRAB dataset, then
re-split to produce a larger test set.

Use case: you have trab_dataset.json with 598 snippets (n_test=90) and
want to reach n_test≈300 by collecting ~400 fresh commits.

The script:
  1. Reads the existing trab_dataset.json to discover already-seen commit hashes.
  2. Collects --n-new commits, skipping any hash already in the corpus.
  3. Annotates the new snippets with Claude Sonnet 4.6 (batch API).
  4. Merges old + new snippets and re-splits using the current TRAB_CONFIG ratios.
  5. Writes trab_{dataset,train,val,test}.json.

Usage:
  python scripts/extend_trab_dataset.py \\
      --existing data/trab/trab_dataset.json \\
      --n-new 400 \\
      --output data/trab/

After running, update TRAB_CONFIG in config.py:
  "train_ratio": 0.50, "val_ratio": 0.00, "test_ratio": 0.50

Then re-run experiments:
  bash option_b_run.sh --skip-collect
"""

from __future__ import annotations
import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("extend_trab")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extend TRAB dataset with additional annotated commits"
    )
    parser.add_argument(
        "--existing", default="data/trab/trab_dataset.json",
        help="Path to the existing trab_dataset.json",
    )
    parser.add_argument(
        "--n-new", type=int, default=400,
        help="Number of additional commits to collect (default: 400 → ~300 new snippets)",
    )
    parser.add_argument("--output", default="data/trab/")
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument(
        "--no-annotate", action="store_true",
        help="Skip LLM annotation (use Tier-1 only). Saves ~$0.40 but reduces coverage.",
    )
    args = parser.parse_args()

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    gh_token = os.getenv("GITHUB_TOKEN", "")
    if not api_key and not args.no_annotate:
        logger.error("ANTHROPIC_API_KEY not set. Export it or use --no-annotate.")
        sys.exit(1)
    if not gh_token:
        logger.error("GITHUB_TOKEN not set.")
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load existing corpus ───────────────────────────────────────────────
    from trustse.dataset.trab_dataset import TRABSnippet, TRABDataset, build_trab_dataset
    from trustse.config import TRAB_CONFIG, RANDOM_SEED

    logger.info("Loading existing corpus from %s", args.existing)
    with open(args.existing) as f:
        raw_existing = json.load(f)
    existing_data = raw_existing.get("snippets", raw_existing if isinstance(raw_existing, list) else [])
    seen_hashes   = {s.get("commit_hash", "") for s in existing_data if s.get("commit_hash")}
    logger.info(
        "Existing corpus: %d snippets, %d unique commit hashes",
        len(existing_data), len(seen_hashes),
    )

    # ── Collect new commits ────────────────────────────────────────────────
    from scripts.collect_trab_dataset import search_ai_commits
    import requests

    session = requests.Session()
    session.headers["Authorization"] = f"token {gh_token}"
    session.headers["Accept"] = "application/vnd.github.v3+json"

    logger.info("Collecting %d new commits (skipping %d seen hashes)…", args.n_new, len(seen_hashes))
    all_new_raw = search_ai_commits(session, n_target=args.n_new * 2)  # over-collect, then filter

    new_raw = [r for r in all_new_raw if r.get("commit_hash", "") not in seen_hashes]
    logger.info("Collected %d new unique snippets (before annotation)", len(new_raw))

    if not new_raw:
        logger.warning("No new commits found. Corpus may already be saturated for these queries.")
        sys.exit(0)

    # ── Annotate new snippets ──────────────────────────────────────────────
    if not args.no_annotate:
        logger.info("Annotating %d snippets with %s (batch API)…", len(new_raw), args.model)
        from trustse.dataset.batch_annotator import TRABBatchAnnotator
        annotator = TRABBatchAnnotator(model=args.model, api_key=api_key)
        new_raw = annotator.annotate_batch(new_raw)

    # ── Build new TRABSnippets from raw ───────────────────────────────────
    new_dataset = build_trab_dataset(
        snippets_raw=new_raw,
        annotate_with_llm=False,   # already annotated
        anthropic_key=api_key,
    )
    logger.info(
        "New snippets: %d  (defect rate %.1f%%)",
        len(new_dataset), sum(s.has_defect for s in new_dataset.snippets) / max(1, len(new_dataset)) * 100,
    )

    # ── Merge with existing ────────────────────────────────────────────────
    existing_snippets = []
    for s_dict in existing_data:
        try:
            fields = {k: v for k, v in s_dict.items() if k in TRABSnippet.__dataclass_fields__}
            existing_snippets.append(TRABSnippet(**fields))
        except Exception as exc:
            logger.debug("Skipping malformed snippet: %s", exc)

    all_snippets  = existing_snippets + new_dataset.snippets
    logger.info("Merged corpus: %d snippets total", len(all_snippets))

    # ── Re-split with current TRAB_CONFIG ─────────────────────────────────
    from sklearn.model_selection import train_test_split
    cfg     = TRAB_CONFIG
    labels  = [int(s.has_defect) for s in all_snippets]
    indices = list(range(len(all_snippets)))

    if cfg["val_ratio"] == 0.0:
        train_idx, test_idx = train_test_split(
            indices, test_size=cfg["test_ratio"],
            stratify=labels, random_state=RANDOM_SEED,
        )
        val_idx: list = []
    else:
        train_idx, tmp_idx = train_test_split(
            indices, test_size=(cfg["val_ratio"] + cfg["test_ratio"]),
            stratify=labels, random_state=RANDOM_SEED,
        )
        tmp_labels = [labels[i] for i in tmp_idx]
        val_size   = cfg["val_ratio"] / (cfg["val_ratio"] + cfg["test_ratio"])
        val_idx, test_idx = train_test_split(
            tmp_idx, test_size=1 - val_size,
            stratify=tmp_labels, random_state=RANDOM_SEED,
        )

    for i in train_idx: all_snippets[i].split = "train"
    for i in val_idx:   all_snippets[i].split = "val"
    for i in test_idx:  all_snippets[i].split = "test"

    merged_ds = TRABDataset(snippets=all_snippets)
    merged_ds.save(str(out_dir / "trab_dataset.json"))

    for split in ("train", "val", "test"):
        sd = merged_ds.get_split(split)
        if sd.snippets:
            sd.save(str(out_dir / f"trab_{split}.json"))
            n_defect = sum(s.has_defect for s in sd.snippets)
            logger.info(
                "  %s: %d snippets  defect_rate=%.1f%%",
                split, len(sd), n_defect / len(sd) * 100,
            )

    # ── Summary ───────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("TRAB Dataset Extended Successfully")
    print("=" * 60)
    print(f"  Original corpus   : {len(existing_data)} snippets")
    print(f"  New snippets added: {len(new_dataset.snippets)}")
    print(f"  Merged total      : {len(all_snippets)} snippets")
    print(f"  Train             : {len(train_idx)} snippets")
    print(f"  Val               : {len(val_idx)} snippets")
    print(f"  Test              : {len(test_idx)} snippets")
    print(f"  Defect rate       : {sum(labels)/len(labels):.1%}")
    print()
    print(f"  Statistical power gain:")
    print(f"    n_test was 90  →  now {len(test_idx)}")
    print(f"    At α=0.05, Wilcoxon power vs SonarQube:")
    print(f"    n=90 : ~60%    n={len(test_idx)}: ~85%  (estimated)")
    print()
    print(f"Next step:")
    print(f"  bash option_b_run.sh --skip-collect")


if __name__ == "__main__":
    main()

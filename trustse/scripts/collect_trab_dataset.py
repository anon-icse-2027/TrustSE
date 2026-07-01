#!/usr/bin/env python3
"""
scripts/collect_trab_dataset.py
---------------------------------
Collect the TRAB dataset using the GitHub Search Commits API.

This approach searches GitHub for commits whose messages contain AI tool
keywords (copilot, chatgpt, cursor ...) across ALL public repositories —
not just a hand-picked seed list. This finds commits with explicit AI
provenance regardless of what project they came from.

Requires:
  - GITHUB_TOKEN  (github.com → Settings → Developer settings → Tokens)
  - ANTHROPIC_API_KEY  (only if using --annotate-llm)

Usage:
  python scripts/collect_trab_dataset.py --n-commits 500 --output data/trab/
  python scripts/collect_trab_dataset.py --n-commits 500 --annotate-llm --batch
  python scripts/collect_trab_dataset.py --n-commits 500 --free-annotator gemini
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("collect_trab")

# Search terms that signal AI-generated code in commit messages
AI_SEARCH_TERMS = [
    "copilot",
    "chatgpt",
    "cursor ai",
    "gpt-4",
    "claude ai",
    "ai generated",
    "llm generated",
    "codex",
]

# GitHub language filter — Python is primary; add others to widen the corpus
LANGUAGES = ["python", "javascript", "typescript", "java", "go"]


def _lookup_batch(code, all_raw, batch_results):
    """Match a code snippet back to its pre-computed batch label."""
    for raw_item, result in zip(all_raw, batch_results):
        if raw_item.get("code", "") == code:
            return result
    return (None, 0.0, None)


def search_ai_commits(
    token: str,
    n_target: int = 500,
    languages: Optional[List[str]] = None,
    min_additions: int = 5,     # skip trivially small diffs
) -> List[Dict]:
    """
    Query the GitHub Search Commits API for commits mentioning AI tools.

    Returns a list of raw snippet dicts ready for build_trab_dataset().

    Rate limits:
      Search API  : 30 requests/minute  (2,000 with auth — well within limits)
      Core API    : 5,000 requests/hour (for fetching individual commit diffs)
    """
    import requests

    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.cloak-preview+json",   # required for search/commits
        "X-GitHub-Api-Version": "2022-11-28",
    }
    session = requests.Session()
    session.headers.update(headers)

    langs = languages or LANGUAGES
    all_raw: List[Dict] = []
    seen_shas: set = set()

    for term in AI_SEARCH_TERMS:
        if len(all_raw) >= n_target:
            break

        for lang in langs:
            if len(all_raw) >= n_target:
                break

            query = f"{term} language:{lang}"
            logger.info(f'Searching: "{query}"')

            page = 1
            while len(all_raw) < n_target and page <= 5:
                url = "https://api.github.com/search/commits"
                params = {
                    "q": query,
                    "sort": "indexed",
                    "order": "desc",
                    "per_page": 100,
                    "page": page,
                }
                try:
                    resp = session.get(url, params=params, timeout=30)

                    # Handle rate limit
                    if resp.status_code == 429 or resp.status_code == 403:
                        reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
                        wait = max(1, reset - int(time.time()) + 2)
                        logger.warning(f"Rate limited — waiting {wait}s")
                        time.sleep(wait)
                        continue

                    resp.raise_for_status()
                    data = resp.json()

                except Exception as e:
                    logger.warning(f"Search request failed: {e}")
                    time.sleep(5)
                    break

                commits = data.get("items", [])
                if not commits:
                    break

                logger.info(f'  Page {page}: {len(commits)} commits (total found: {data.get("total_count", "?")})')

                for commit_item in commits:
                    if len(all_raw) >= n_target:
                        break

                    sha = commit_item.get("sha", "")
                    if sha in seen_shas:
                        continue
                    seen_shas.add(sha)

                    repo_full = commit_item.get("repository", {}).get("full_name", "")
                    commit_msg = commit_item.get("commit", {}).get("message", "")
                    commit_url = commit_item.get("url", "")

                    # Fetch the commit diff via Core API
                    snippets = _fetch_commit_snippets(
                        session, repo_full, sha, commit_msg, lang, min_additions
                    )
                    all_raw.extend(snippets)
                    if snippets:
                        logger.info(f"  + {len(snippets)} snippet(s) from {repo_full}@{sha[:8]}")

                    # Gentle rate limiting — stay well under 5000/hour
                    time.sleep(0.25)

                page += 1
                time.sleep(1)   # between search pages

    logger.info(f"Total snippets collected: {len(all_raw)}")
    return all_raw


def _fetch_commit_snippets(
    session,
    repo_full: str,
    sha: str,
    commit_msg: str,
    language: str,
    min_additions: int,
) -> List[Dict]:
    """Fetch the diff for one commit and extract added code snippets."""
    ext_map = {
        "python": ".py", "javascript": ".js", "typescript": ".ts",
        "java": ".java", "go": ".go",
    }
    ext = ext_map.get(language, ".py")

    try:
        url = f"https://api.github.com/repos/{repo_full}/commits/{sha}"
        resp = session.get(url, timeout=30)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.debug(f"Failed to fetch commit {sha}: {e}")
        return []

    snippets = []
    for file_info in data.get("files", []):
        filename = file_info.get("filename", "")
        if not filename.endswith(ext):
            continue
        additions = file_info.get("additions", 0)
        if additions < min_additions:
            continue

        patch = file_info.get("patch", "")
        if not patch:
            continue

        # Extract added lines from the unified diff
        added_lines = [
            line[1:]   # strip leading "+"
            for line in patch.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        if len(added_lines) < 3:
            continue

        code = "\n".join(added_lines)
        intent = commit_msg.split("\n")[0][:200]   # first line of commit message

        # Fetch CI status for this commit from GitHub Checks API
        test_failures, ci_passed = _fetch_ci_status(session, repo_full, sha)

        snippets.append({
            "code": code,
            "commit_hash": sha,
            "repo": repo_full,
            "commit_message": commit_msg,
            "ai_tool": _detect_tool(commit_msg),
            "file_path": filename,
            "test_failures": test_failures,
            "ci_passed": ci_passed,
            "intent": intent,
            "language": language,
        })

    return snippets


def _fetch_ci_status(session, repo_full: str, sha: str) -> tuple:
    """
    Fetch CI check results for a specific commit via the GitHub Checks API.
    Returns (test_failures: int, ci_passed: bool).

    Uses GET /repos/{owner}/{repo}/commits/{sha}/check-runs
    Falls back to (0, False) on any error (non-critical data).
    """
    try:
        url = f"https://api.github.com/repos/{repo_full}/commits/{sha}/check-runs"
        resp = session.get(url, timeout=10, params={"per_page": 20})
        if resp.status_code != 200:
            return 0, False

        data = resp.json()
        runs = data.get("check_runs", [])
        if not runs:
            return 0, False

        failed = sum(
            1 for r in runs
            if r.get("conclusion") in ("failure", "timed_out", "action_required")
        )
        success_all = all(
            r.get("conclusion") in ("success", "skipped", "neutral", None)
            for r in runs
        )
        return failed, success_all and failed == 0

    except Exception:
        return 0, False   # non-critical — annotation still works via Tier-2


def _detect_tool(msg: str) -> str:
    """Identify the AI tool from the commit message."""
    msg_lower = msg.lower()
    if "copilot" in msg_lower:
        return "copilot"
    if "chatgpt" in msg_lower or "gpt-4" in msg_lower or "gpt4" in msg_lower:
        return "chatgpt"
    if "cursor" in msg_lower:
        return "cursor"
    if "claude" in msg_lower:
        return "claude"
    if "codex" in msg_lower:
        return "codex"
    return "unknown_ai"


def main():
    parser = argparse.ArgumentParser(description="Collect TRAB dataset via GitHub Search API")
    parser.add_argument("--n-commits", type=int, default=500,
                        help="Target number of AI-generated snippets to collect")
    parser.add_argument("--output", default="data/trab")
    parser.add_argument("--languages", nargs="+", default=None,
                        help="Languages to search (default: python javascript typescript java go)")
    parser.add_argument("--annotate-llm", action="store_true",
                        help="Use Claude API for Tier-2 annotation (needs ANTHROPIC_API_KEY)")
    parser.add_argument("--model", default="claude-sonnet-4-6",
                        help="Claude model for annotation (default: Haiku 4.5, ~$0.60/500 snippets batch)")
    parser.add_argument("--batch", action="store_true",
                        help="Use Anthropic Batch API for 50%% discount")
    parser.add_argument("--free-annotator",
                        choices=["ollama", "gemini", "groq", "hf", "static"],
                        default=None,
                        help="Use a free annotator instead of Claude API")
    parser.add_argument("--min-additions", type=int, default=5,
                        help="Minimum lines added per file to include (default: 5)")
    args = parser.parse_args()

    token = os.getenv("GITHUB_TOKEN")
    if not token:
        logger.error("GITHUB_TOKEN not set. Get one at github.com/settings/tokens")
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Search for AI commits ─────────────────────────────────────
    logger.info(f"Searching GitHub for {args.n_commits} AI-generated code snippets...")
    all_raw = search_ai_commits(
        token=token,
        n_target=args.n_commits,
        languages=args.languages,
        min_additions=args.min_additions,
    )

    if not all_raw:
        logger.error("No snippets found. Check GITHUB_TOKEN and network access.")
        sys.exit(1)

    # Save raw snippets for inspection / resume
    raw_path = out_dir / "trab_raw.json"
    with open(raw_path, "w") as f:
        json.dump(all_raw, f, indent=2)
    logger.info(f"Raw snippets saved → {raw_path}")

    # ── Step 2: Annotate ──────────────────────────────────────────────────
    from trustse.dataset.trab_dataset import build_trab_dataset

    annotate_fn = None
    if args.free_annotator:
        from trustse.dataset.free_annotators import get_annotator
        ann = get_annotator(args.free_annotator)
        annotate_fn = ann.annotate
        logger.info(f"Using free annotator: {args.free_annotator}")

    elif args.annotate_llm and args.batch:
        from trustse.dataset.batch_annotator import (
            BatchAnnotator, SnippetInput, BatchNotFinishedError
        )
        logger.info(f"Using Batch API → model={args.model}")
        batch_ann = BatchAnnotator(model=args.model)
        snippet_inputs = [
            SnippetInput(idx=i, code=r.get("code", ""), intent=r.get("intent", ""))
            for i, r in enumerate(all_raw)
        ]
        try:
            batch_results = batch_ann.annotate_batch(snippet_inputs)
        except BatchNotFinishedError as e:
            print(str(e))
            sys.exit(0)   # not an error — batch is processing; user should resume
        results_map = {r.get("code", ""): res for r, res in zip(all_raw, batch_results)}
        annotate_fn = lambda code, intent: results_map.get(code, (None, 0.0, None))

    # ── Step 3: Build dataset ─────────────────────────────────────────────
    dataset = build_trab_dataset(
        all_raw,
        annotate_with_llm=(args.annotate_llm and not args.batch and annotate_fn is None),
        anthropic_key=os.getenv("ANTHROPIC_API_KEY"),
        model=args.model,
        annotate_fn=annotate_fn,
    )

    # ── Step 4: Save splits ───────────────────────────────────────────────
    dataset.save(str(out_dir / "trab_dataset.json"))
    for split in ("train", "val", "test"):
        split_ds = dataset.get_split(split)
        split_ds.save(str(out_dir / f"trab_{split}.json"))
        logger.info(f"  {split}: {len(split_ds)} labelled snippets")

    logger.info(f"\nDataset saved to {out_dir}")
    print(json.dumps(dataset.metadata, indent=2))


if __name__ == "__main__":
    main()




if __name__ == "__main__":
    main()

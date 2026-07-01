"""
trustse/dataset/batch_annotator.py
-------------------------------------
Anthropic Message Batches API annotator.  Compatible with anthropic >= 0.40.0.

Submits all snippets in a single batch for a 50% cost discount:
    Haiku 4.5  standard → $0.40   batch → $0.20  (500 snippets)
    Sonnet 4.6 standard → $1.21   batch → $0.60

Batch processing is asynchronous.  Typical completion time:
    < 20 snippets  →  under 1 minute
    ~500 snippets  →  5-15 minutes
    Anthropic SLA  →  up to 24 hours

If the script is interrupted before the batch completes, resume with:
    BatchAnnotator.resume_batch("<batch_id>")
The batch_id is printed when submitted and saved to data/trab/.last_batch_id
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_DEFECT_TYPES = (
    "logic_error, api_misuse, security_vulnerability, performance_issue, "
    "off_by_one, null_dereference, resource_leak, type_error"
)

# File that stores the last submitted batch_id so it can be resumed
_LAST_BATCH_ID_FILE = Path("data/trab/.last_batch_id")


def _build_prompt(code: str, intent: Optional[str]) -> str:
    intent_str = f"Intended behaviour: {intent}" if intent else ""
    return (
        f"Analyse this code snippet for defects. {intent_str}\n\n"
        f"```python\n{code[:1800]}\n```\n\n"
        f"Reply ONLY with JSON (no markdown fences):\n"
        f'{{"has_defect":true|false,"confidence":0.0-1.0,'
        f'"defect_type":"one of [{_DEFECT_TYPES}] or null",'
        f'"reasoning":"brief explanation (≤15 words)"}}'
    )


def _parse(text: str) -> Tuple[Optional[bool], float, Optional[str]]:
    text = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None, 0.0, None
    try:
        obj = json.loads(m.group())
        return (
            bool(obj.get("has_defect")),
            float(obj.get("confidence", 0.5)),
            obj.get("defect_type"),
        )
    except (json.JSONDecodeError, ValueError):
        return None, 0.0, None


@dataclass
class SnippetInput:
    idx: int
    code: str
    intent: Optional[str] = None


class BatchAnnotator:
    """
    Annotates snippets via the Anthropic Message Batches API.

    Parameters
    ----------
    model      : Claude model string (default: claude-haiku-4-5-20251001)
    api_key    : Falls back to ANTHROPIC_API_KEY env var
    poll_secs  : Seconds between status polls while waiting (default 20)
    max_wait   : Hard timeout in seconds (default 7200 = 2 hours).
                 If exceeded, the batch_id is saved and annotate_batch()
                 raises BatchNotFinishedError with resume instructions.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
        poll_secs: int = 20,
        max_wait: int = 7200,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.poll_secs = poll_secs
        self.max_wait = max_wait

    # ── Main entry point ──────────────────────────────────────────────────

    def annotate_batch(
        self, snippets: List[SnippetInput]
    ) -> List[Tuple[Optional[bool], float, Optional[str]]]:
        """
        Submit all snippets as one batch.  Blocks until the batch is ended.

        Returns results in the same order as the input list.
        Each result: (has_defect, confidence, defect_type).
        """
        if not self.api_key:
            logger.error("ANTHROPIC_API_KEY not set")
            return [(None, 0.0, None)] * len(snippets)

        try:
            import anthropic
        except ImportError:
            logger.error("Run:  pip install 'anthropic>=0.40.0'")
            return [(None, 0.0, None)] * len(snippets)

        client = anthropic.Anthropic(api_key=self.api_key)

        # ── Build and submit ───────────────────────────────────────────────
        logger.info(f"Submitting batch: {len(snippets)} snippets → {self.model}")
        requests = [
            {
                "custom_id": f"snippet-{s.idx:06d}",
                "params": {
                    "model": self.model,
                    "max_tokens": 180,
                    "messages": [
                        {"role": "user", "content": _build_prompt(s.code, s.intent)}
                    ],
                },
            }
            for s in snippets
        ]

        batch = client.messages.batches.create(requests=requests)
        batch_id = batch.id
        _save_batch_id(batch_id)

        logger.info(f"Batch submitted: id={batch_id}")
        print(f"\n  → Batch ID : {batch_id}")
        print(f"  → Monitor  : https://console.anthropic.com/batches/{batch_id}")
        print(f"  → Resume   : BatchAnnotator().resume_batch('{batch_id}', {len(snippets)})")
        print()

        # ── Wait for completion ────────────────────────────────────────────
        final_status = self._wait_for_batch(client, batch_id, len(snippets))

        if final_status != "ended":
            raise BatchNotFinishedError(
                batch_id=batch_id,
                status=final_status,
                n_snippets=len(snippets),
            )

        # ── Collect results ────────────────────────────────────────────────
        return self._collect_results(client, batch_id, snippets)

    # ── Resume a previously-submitted batch ───────────────────────────────

    def resume_batch(
        self,
        batch_id: str,
        snippets: List[SnippetInput],
    ) -> List[Tuple[Optional[bool], float, Optional[str]]]:
        """
        Wait for a previously-submitted batch and collect results.

        Use this when the original annotate_batch() call was interrupted
        or timed out before the batch finished.

        batch_id  : from the original run's console output or data/trab/.last_batch_id
        snippets  : the same SnippetInput list passed to the original call
                    (needed to map custom_ids back to results in order)
        """
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)

        # Check current status
        batch = client.messages.batches.retrieve(batch_id)
        status = batch.processing_status
        logger.info(f"Resuming batch {batch_id}: current status={status}")
        print(f"  → Batch {batch_id}: status={status}")

        if status != "ended":
            print(f"  → Still processing — waiting up to {self.max_wait}s...")
            status = self._wait_for_batch(client, batch_id, len(snippets))

        if status != "ended":
            raise BatchNotFinishedError(batch_id=batch_id, status=status, n_snippets=len(snippets))

        return self._collect_results(client, batch_id, snippets)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _wait_for_batch(
        self, client, batch_id: str, total: int
    ) -> str:
        """
        Poll until processing_status == 'ended' or max_wait is exceeded.
        Returns the final processing_status string.
        """
        start = time.time()
        spinner = 0
        last_status = "unknown"

        while True:
            elapsed = int(time.time() - start)

            try:
                batch = client.messages.batches.retrieve(batch_id)
            except Exception as e:
                logger.warning(f"retrieve() failed: {e} — retrying in {self.poll_secs}s")
                time.sleep(self.poll_secs)
                continue

            last_status = batch.processing_status
            counts = batch.request_counts
            done = getattr(counts, "succeeded", 0) + getattr(counts, "errored", 0)
            pct  = done / max(total, 1) * 100
            dots = "." * (spinner % 4 + 1)

            print(
                f"\r  [{elapsed:4d}s] {last_status:<12}  {done}/{total} "
                f"({pct:.0f}%) {dots}   ",
                end="", flush=True,
            )
            spinner += 1

            if last_status == "ended":
                print()
                logger.info(
                    f"Batch ended — succeeded={getattr(counts,'succeeded',0)}  "
                    f"errored={getattr(counts,'errored',0)}"
                )
                return last_status

            if elapsed > self.max_wait:
                print()
                logger.warning(
                    f"Max wait ({self.max_wait}s) exceeded.  "
                    f"Batch {batch_id} is still {last_status}.\n"
                    f"Resume later with:\n"
                    f"  BatchAnnotator().resume_batch('{batch_id}', snippet_inputs)"
                )
                return last_status

            time.sleep(self.poll_secs)

    def _collect_results(
        self,
        client,
        batch_id: str,
        snippets: List[SnippetInput],
    ) -> List[Tuple[Optional[bool], float, Optional[str]]]:
        """
        Stream results from a completed batch.
        Retries up to 3 times if results_url is momentarily unavailable
        (can happen in the first few seconds after 'ended' status appears).
        """
        import anthropic

        results_map: Dict[str, Tuple] = {}
        last_exc: Optional[Exception] = None

        for attempt in range(3):
            try:
                for item in client.messages.batches.results(batch_id):
                    cid = item.custom_id
                    result = item.result
                    if result.type == "succeeded":
                        text = result.message.content[0].text
                        results_map[cid] = _parse(text)
                    else:
                        logger.debug(f"{cid}: result type={result.type}")
                        results_map[cid] = (None, 0.0, None)
                break   # success — exit retry loop

            except anthropic.AnthropicError as e:
                last_exc = e
                if attempt < 2:
                    wait = 30 * (attempt + 1)   # 30s, then 60s
                    logger.warning(
                        f"results() not ready yet (attempt {attempt+1}/3) — "
                        f"waiting {wait}s.  Error: {e}"
                    )
                    time.sleep(wait)
                else:
                    logger.error(f"results() failed after 3 attempts: {e}")
                    raise

        out = [
            results_map.get(f"snippet-{s.idx:06d}", (None, 0.0, None))
            for s in snippets
        ]
        succeeded = sum(1 for r in out if r[0] is not None)
        logger.info(f"Collected {succeeded}/{len(snippets)} annotations")
        return out

    # ── Single-request fallback (standard pricing) ────────────────────────

    def annotate_single(
        self, code: str, intent: Optional[str]
    ) -> Tuple[Optional[bool], float, Optional[str]]:
        """Synchronous single request — no batch discount."""
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self.api_key)
            msg = client.messages.create(
                model=self.model,
                max_tokens=180,
                messages=[{"role": "user", "content": _build_prompt(code, intent)}],
            )
            return _parse(msg.content[0].text)
        except Exception as e:
            logger.warning(f"Single annotation failed: {e}")
            return None, 0.0, None


# ── Helper: save / load batch_id for resume ────────────────────────────────

def _save_batch_id(batch_id: str) -> None:
    try:
        _LAST_BATCH_ID_FILE.parent.mkdir(parents=True, exist_ok=True)
        _LAST_BATCH_ID_FILE.write_text(batch_id)
    except OSError as _io_err:
        logger.debug(f"Could not persist batch_id to disk: {_io_err}")   # non-critical


def load_last_batch_id() -> Optional[str]:
    """Return the batch_id from the most recent run, or None."""
    try:
        return _LAST_BATCH_ID_FILE.read_text().strip()
    except FileNotFoundError:
        return None


# ── Custom exception ──────────────────────────────────────────────────────

class BatchNotFinishedError(RuntimeError):
    """Raised when the batch has not reached 'ended' status within max_wait."""

    def __init__(self, batch_id: str, status: str, n_snippets: int):
        self.batch_id = batch_id
        self.status = status
        super().__init__(
            f"\n\nBatch {batch_id!r} is still {status!r} after the wait timeout.\n"
            f"The batch is continuing to process on Anthropic's servers.\n\n"
            f"Resume when ready:\n\n"
            f"    from trustse.dataset.batch_annotator import BatchAnnotator, SnippetInput\n"
            f"    # rebuild snippet_inputs the same way as before, then:\n"
            f"    ann = BatchAnnotator()\n"
            f"    results = ann.resume_batch('{batch_id}', snippet_inputs)\n\n"
            f"Or check status at:\n"
            f"    https://console.anthropic.com/batches/{batch_id}\n"
        )

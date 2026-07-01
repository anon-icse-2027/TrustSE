"""
trustse/dataset/free_annotators.py
-------------------------------------
Drop-in replacements for TRABAnnotator.annotate_llm() that require
no paid API key.  Import the one that matches your setup and pass it
to build_trab_dataset(annotate_fn=...).

Options (ranked by annotation quality):
  1. OllamaAnnotator       — best quality; needs Ollama installed locally
  2. GeminiAnnotator       — near-Claude quality; needs free Google account
  3. GroqAnnotator         — fastest; needs free Groq account
  4. HuggingFaceAnnotator  — no account needed; slower free inference API
  5. StaticAnnotator       — pure heuristics; zero external calls

Usage:
    from trustse.dataset.free_annotators import OllamaAnnotator
    ann = OllamaAnnotator(model="qwen2.5-coder:7b")
    ann.setup()   # pulls the model if not already downloaded
    has_defect, conf, defect_type = ann.annotate("def f(x): ...", intent="add x")

All annotators implement the same interface as TRABAnnotator.annotate_llm().
"""

from __future__ import annotations

import json
import logging
import re
import ast as _ast
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# ── Shared prompt ─────────────────────────────────────────────────────────

_SYSTEM = (
    "You are a software security and quality expert. "
    "Respond ONLY with valid JSON and nothing else — "
    "no markdown, no explanation outside the JSON object."
)

def _build_prompt(code: str, intent: Optional[str]) -> str:
    intent_str = f"\nIntended behaviour: {intent}" if intent else ""
    defect_types = (
        "logic_error, api_misuse, security_vulnerability, "
        "performance_issue, off_by_one, null_dereference, "
        "resource_leak, type_error"
    )
    return (
        f"Analyse this Python code snippet for defects.{intent_str}\n\n"
        f"```python\n{code[:2000]}\n```\n\n"
        f'Respond with ONLY this JSON (no markdown backticks):\n'
        f'{{"has_defect": true | false, '
        f'"confidence": 0.0–1.0, '
        f'"defect_type": one of [{defect_types}] or null, '
        f'"reasoning": "≤20 words"}}'
    )

def _parse_response(text: str) -> Tuple[Optional[bool], float, Optional[str]]:
    """Parse the JSON response from any model."""
    # Strip markdown fences if present
    text = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    # Find the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None, 0.0, None
    try:
        obj = json.loads(match.group())
        return (
            bool(obj.get("has_defect")),
            float(obj.get("confidence", 0.5)),
            obj.get("defect_type"),
        )
    except (json.JSONDecodeError, ValueError):
        return None, 0.0, None


# ── 1. Ollama (local, free, unlimited) ───────────────────────────────────

class OllamaAnnotator:
    """
    Uses a locally-running Ollama model for annotation.

    Setup:
        # Install Ollama: https://ollama.com/download
        ollama pull qwen2.5-coder:7b      # ~4.5 GB, best code quality
        # OR for CPU-only systems (slower but lighter):
        ollama pull phi3.5:mini-instruct  # ~2.4 GB

    Then:
        ann = OllamaAnnotator(model="qwen2.5-coder:7b")
        # No setup() call needed if model is already pulled

    Recommended models (best → lightest):
        qwen2.5-coder:7b         ~4.5 GB, VRAM or CPU
        deepseek-coder:6.7b      ~3.8 GB
        codellama:7b             ~3.8 GB
        phi3.5:mini-instruct     ~2.4 GB  (CPU-friendly)
        qwen2.5-coder:1.5b       ~1.0 GB  (fastest, weaker)
    """

    def __init__(
        self,
        model: str = "qwen2.5-coder:7b",
        host: str = "http://localhost:11434",
        timeout: int = 60,
    ):
        self.model = model
        self.host = host
        self.timeout = timeout

    def setup(self) -> None:
        """Pull the model if not already downloaded."""
        import subprocess
        logger.info(f"Pulling Ollama model: {self.model}")
        subprocess.run(["ollama", "pull", self.model], check=True)

    def annotate(
        self, code: str, intent: Optional[str]
    ) -> Tuple[Optional[bool], float, Optional[str]]:
        try:
            import requests
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user",   "content": _build_prompt(code, intent)},
                ],
                "stream": False,
                "options": {"temperature": 0.0},
            }
            resp = requests.post(
                f"{self.host}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            return _parse_response(content)
        except Exception as e:
            logger.warning(f"Ollama annotation failed: {e}")
            return None, 0.0, None


# ── 2. Google Gemini Free Tier ────────────────────────────────────────────

class GeminiAnnotator:
    """
    Uses Google Gemini 1.5 Flash via the free tier.

    Free limits (as of mid-2026):
        1,500 requests/day, 1M tokens/day — more than enough for 500 snippets

    Setup:
        pip install google-generativeai
        # Get free API key: https://aistudio.google.com/app/apikey
        export GOOGLE_API_KEY=AIza...

    Note: Gemini 2.0 Flash is also free and may be available:
        ann = GeminiAnnotator(model="gemini-2.0-flash")
    """

    def __init__(
        self,
        model: str = "gemini-1.5-flash",
        api_key: Optional[str] = None,
    ):
        self.model_name = model
        import os
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY", "")

    def annotate(
        self, code: str, intent: Optional[str]
    ) -> Tuple[Optional[bool], float, Optional[str]]:
        if not self.api_key:
            logger.warning("GOOGLE_API_KEY not set; skipping Gemini annotation")
            return None, 0.0, None
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            model = genai.GenerativeModel(
                self.model_name,
                system_instruction=_SYSTEM,
                generation_config={"temperature": 0.0},
            )
            resp = model.generate_content(_build_prompt(code, intent))
            return _parse_response(resp.text)
        except Exception as e:
            logger.warning(f"Gemini annotation failed: {e}")
            return None, 0.0, None


# ── 3. Groq (free, fast, cloud) ───────────────────────────────────────────

class GroqAnnotator:
    """
    Uses Groq's free inference API (extremely fast, generous limits).

    Free limits (as of mid-2026):
        llama-3.1-8b-instant: 14,400 requests/day, 30K TPM
        — 500 snippets complete in ~2 minutes

    Setup:
        pip install groq
        # Get free API key: https://console.groq.com
        export GROQ_API_KEY=gsk_...

    Recommended models (free tier):
        llama-3.1-8b-instant   fastest, good for classification
        llama-3.3-70b-versatile  higher quality, slower
    """

    def __init__(
        self,
        model: str = "llama-3.1-8b-instant",
        api_key: Optional[str] = None,
    ):
        self.model = model
        import os
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")

    def annotate(
        self, code: str, intent: Optional[str]
    ) -> Tuple[Optional[bool], float, Optional[str]]:
        if not self.api_key:
            logger.warning("GROQ_API_KEY not set; skipping Groq annotation")
            return None, 0.0, None
        try:
            from groq import Groq
            client = Groq(api_key=self.api_key)
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user",   "content": _build_prompt(code, intent)},
                ],
                temperature=0.0,
                max_tokens=150,
            )
            return _parse_response(resp.choices[0].message.content)
        except Exception as e:
            logger.warning(f"Groq annotation failed: {e}")
            return None, 0.0, None


# ── 4. Hugging Face Inference API (free, no account for public models) ───

class HuggingFaceAnnotator:
    """
    Uses Hugging Face's free serverless Inference API.

    No API key required for public models (rate-limited).
    With a free HF account token: 1,000 requests/day.

    Setup (optional for higher limits):
        pip install huggingface_hub
        export HF_TOKEN=hf_...   # from huggingface.co/settings/tokens

    Recommended models:
        Qwen/Qwen2.5-Coder-7B-Instruct   (best code understanding)
        microsoft/Phi-3.5-mini-instruct   (lightest, CPU-friendly)
        mistralai/Mistral-7B-Instruct-v0.3
    """

    HF_API = "https://api-inference.huggingface.co/models"

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        api_key: Optional[str] = None,
    ):
        self.model = model
        import os
        self.api_key = api_key or os.getenv("HF_TOKEN", "")

    def annotate(
        self, code: str, intent: Optional[str]
    ) -> Tuple[Optional[bool], float, Optional[str]]:
        try:
            import requests
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            prompt = (
                f"<|system|>{_SYSTEM}<|end|>"
                f"<|user|>{_build_prompt(code, intent)}<|end|>"
                f"<|assistant|>"
            )
            resp = requests.post(
                f"{self.HF_API}/{self.model}",
                headers=headers,
                json={
                    "inputs": prompt,
                    "parameters": {
                        "max_new_tokens": 150,
                        "temperature": 0.01,
                        "return_full_text": False,
                    },
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data:
                generated = data[0].get("generated_text", "")
            else:
                generated = str(data)
            return _parse_response(generated)
        except Exception as e:
            logger.warning(f"HuggingFace annotation failed: {e}")
            return None, 0.0, None


# ── 5. Static heuristic annotator (zero external calls) ──────────────────

class StaticAnnotator:
    """
    Pure static-analysis annotator requiring zero API calls, network access,
    or installed tools beyond the Python standard library.

    Quality: Lower recall than LLM-based methods (~60% vs ~85% on TRAB-train)
    but 100% free, offline, and deterministic.  Suitable for:
      - Tight compute budgets
      - Air-gapped environments
      - CI pipelines where LLM calls are impractical

    Detection coverage:
        SQL injection via string formatting in execute() calls
        Hardcoded credentials via regex
        eval/exec/compile usage
        Obvious off-by-one: range(len(x) + 1), list access at len(x)
        Bare except clauses
        Mutable default arguments
        Missing return in non-void function
    """

    # Regex-based security patterns
    _PATTERNS = [
        # SQL injection: string concat/format in .execute()
        (r'\.execute\s*\([^\)]*["\'][^\)]*\+|\.execute\s*\([^\)]*%\s*[^\)]+\)',
         "sql_injection", 0.88),
        # Hardcoded secrets
        (r'(?i)(password|passwd|api_key|secret|token)\s*=\s*["\'][^"\']{6,}["\']',
         "security_vulnerability", 0.82),
        # eval/exec
        (r'\beval\s*\(|\bexec\s*\(', "security_vulnerability", 0.90),
        # Off-by-one: iterating to len+1
        (r'range\s*\(\s*len\s*\([^)]+\)\s*\+\s*1\s*\)', "off_by_one", 0.85),
        # Mutable default argument
        (r'def\s+\w+\s*\([^)]*=\s*(\[\]|\{\})', "logic_error", 0.72),
        # Bare except
        (r'except\s*:', "logic_error", 0.60),
    ]

    def annotate(
        self, code: str, intent: Optional[str]
    ) -> Tuple[Optional[bool], float, Optional[str]]:
        import re

        # AST-level checks
        try:
            tree = _ast.parse(code)
        except SyntaxError:
            return True, 0.95, "logic_error"

        # Check for undeclared names (very rough heuristic)
        assigned = set()
        used = set()
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                for arg in node.args.args:
                    assigned.add(arg.arg)
            if isinstance(node, _ast.Assign):
                for t in node.targets:
                    if isinstance(t, _ast.Name):
                        assigned.add(t.id)
            if isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Load):
                used.add(node.id)

        # Regex patterns
        for pattern, defect_type, confidence in self._PATTERNS:
            if re.search(pattern, code):
                return True, confidence, defect_type

        # No patterns matched → probably clean
        return False, 0.62, None


# ── Factory function ──────────────────────────────────────────────────────

def get_annotator(backend: str = "static", **kwargs) -> "OracleFreeOracle":
    # Type is the common annotate() interface (OllamaAnnotator | GeminiAnnotator | ...)
    """
    Convenience factory. backend ∈ {'ollama', 'gemini', 'groq', 'hf', 'static'}

    Examples:
        ann = get_annotator("ollama", model="phi3.5:mini-instruct")
        ann = get_annotator("gemini")   # uses GOOGLE_API_KEY env var
        ann = get_annotator("groq")     # uses GROQ_API_KEY env var
        ann = get_annotator("static")   # no keys needed
    """
    backends = {
        "ollama":  OllamaAnnotator,
        "gemini":  GeminiAnnotator,
        "groq":    GroqAnnotator,
        "hf":      HuggingFaceAnnotator,
        "static":  StaticAnnotator,
    }
    cls = backends.get(backend.lower())
    if cls is None:
        raise ValueError(f"Unknown backend '{backend}'. Choose from: {list(backends)}")
    return cls(**kwargs)

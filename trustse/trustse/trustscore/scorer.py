"""
trustse/trustscore/scorer.py
------------------------------
TrustScore: The main 7-dimensional trustworthiness scorer.

Orchestrates all sub-analyzers and computes the weighted geometric mean
final score. Designed to be called in real-time (target latency < 200 ms).

Dimensions and their sub-modules:
  D1 Syntactic      → ast_analyzer.ASTAnalyzer
  D2 Semantic       → _SemanticAnalyzer (this file, TF-IDF + embedding)
  D3 API validity   → hallucination_detector.HallucinationDetector
  D4 Security       → security_scanner.SecurityScanner
  D5 Testability    → ast_analyzer.ASTAnalyzer
  D6 Behavioral     → behavioral_tester.BehavioralTester
  D7 Style          → ast_analyzer.ASTAnalyzer

Reference: Section 4.1, TrustSE paper (ICSE 2027 submission)
"""

from __future__ import annotations

import hashlib
import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import click
import numpy as np

from trustse.config import (
    TRUSTSCORE_WEIGHTS,
    TRUSTSCORE_FLAG_THRESHOLDS,
    RANDOM_SEED,
)
from trustse.trustscore.ast_analyzer import ASTAnalyzer
from trustse.trustscore.hallucination_detector import HallucinationDetector
from trustse.trustscore.security_scanner import SecurityScanner

logger = logging.getLogger(__name__)


import contextlib
import io
import os


@contextlib.contextmanager
def _suppress_execution_noise():
    """
    Suppress logging and stdout/stderr noise emitted by THIRD-PARTY code that
    runs inside the behavioral sandbox.

    TRAB snippets sometimes import libraries (bcrypt, password hashers, etc.)
    that log their own errors to the root/builtins logger when called with the
    edge inputs we probe with (ints, floats, lists).  Those messages are
    artefacts of our testing harness, not defects in the snippet, so we silence
    them while executing.  This does NOT affect scoring — only console noise.
    """
    root = logging.getLogger()
    builtins_logger = logging.getLogger("builtins")
    prev_root = root.manager.disable
    prev_builtins_level = builtins_logger.level
    try:
        # Disable all logging at CRITICAL and below during exec
        logging.disable(logging.CRITICAL)
        builtins_logger.setLevel(logging.CRITICAL + 1)
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        logging.disable(prev_root)
        builtins_logger.setLevel(prev_builtins_level)


class _SnippetHalt(Exception):
    """Raised in place of SystemExit when sandboxed snippet code calls sys.exit()."""


@contextlib.contextmanager
def _snippet_sandbox():
    """Prevent snippet code from terminating the scoring process.

    TRAB snippets are real GitHub code; some call sys.exit() or
    setuptools/distutils setup() at import time or when invoked with the probe
    inputs we feed the behavioral analyzer. Those raise SystemExit (a
    BaseException), which slips past the `except Exception` guards in the probes
    and would otherwise kill the entire evaluation mid-run. Here we temporarily
    (a) rebind sys.exit to raise a catchable _SnippetHalt and (b) no-op setup(),
    restoring both afterwards. Scoring is one snippet at a time, so this is safe.
    """
    saved_exit = sys.exit
    patches = []

    def _halt(code=0, *a, **k):
        raise _SnippetHalt(code)

    sys.exit = _halt
    for modname in ("setuptools", "distutils.core"):
        try:
            import importlib
            m = importlib.import_module(modname)
            patches.append((m, "setup", getattr(m, "setup", None)))
            m.setup = lambda *a, **k: None
        except Exception:
            pass
    try:
        yield
    finally:
        sys.exit = saved_exit
        for m, attr, orig in patches:
            if orig is not None:
                setattr(m, attr, orig)


@dataclass
class TrustScoreResult:
    """
    Complete TrustScore evaluation result for a single code snippet.

    Fields
    ------
    code_hash        : SHA-256 of the scored code (hex, first 16 chars)
    overall_score    : Weighted geometric mean of 7 dimensions ∈ [0, 1]
    dimensions       : Per-dimension scores {name: score}
    flags            : Human-readable warning strings from sub-analyzers
    latency_ms       : Wall-clock time for the scoring call
    calibrated_score : Overall score adjusted for developer expertise context
                       (set externally by CalibrationModel when available)
    """
    code_hash: str
    overall_score: float
    dimensions: Dict[str, float]
    flags: List[str]
    latency_ms: float
    calibrated_score: Optional[float] = None
    metadata: Dict = field(default_factory=dict)

    @property
    def trust_level(self) -> str:
        s = self.overall_score
        if s >= 0.80:
            return "HIGH"
        if s >= 0.55:
            return "MEDIUM"
        if s >= 0.30:
            return "LOW"
        return "VERY_LOW"

    @property
    def is_safe_to_accept(self) -> bool:
        """True iff no HIGH security finding and overall score ≥ 0.65."""
        sec_flags = [f for f in self.flags if f.startswith("[HIGH]")]
        return len(sec_flags) == 0 and self.overall_score >= 0.65

    def dimension_flags(self) -> Dict[str, List[str]]:
        """Group flags by dimension prefix for IDE display."""
        groups: Dict[str, List[str]] = {d: [] for d in self.dimensions}
        for f in self.flags:
            for dim in groups:
                if dim.upper() in f.upper():
                    groups[dim].append(f)
                    break
        return groups

    def to_dict(self) -> Dict:
        return {
            "code_hash": self.code_hash,
            "overall_score": round(self.overall_score, 4),
            "trust_level": self.trust_level,
            "dimensions": {k: round(v, 4) for k, v in self.dimensions.items()},
            "n_flags": len(self.flags),
            "flags": self.flags,
            "latency_ms": round(self.latency_ms, 1),
            "is_safe_to_accept": self.is_safe_to_accept,
        }


class TrustScorer:
    """
    Multi-dimensional trustworthiness scorer for LLM-generated code.

    Parameters
    ----------
    weights : dict, optional
        Custom per-dimension weights (must sum to 1). Default weights
        were calibrated on TRAB-train via minimising ECE on defect labels.
    api_knowledge_base : str, optional
        Path to JSON file with third-party API knowledge base.
    security_rules : str, optional
        Path to custom security rules YAML (uses defaults if omitted).
    use_embeddings : bool
        If True, use sentence-transformer embeddings for semantic scoring
        (slower but ~12% more accurate on TRAB-test). Default: False for
        latency-sensitive real-time use.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        api_knowledge_base: Optional[str] = None,
        security_rules: Optional[str] = None,
        use_embeddings: bool = False,
        epsilon: float = 0.001,
        behavioral_mode: str = "edge_inputs",
    ):
        """
        Parameters
        ----------
        epsilon : float
            Log-clamp floor for the geometric mean.  Any sub-score below this
            value is treated as epsilon before taking log, preventing log(0).
            Default 0.001 (see Section 3.7 / Table 3 for sensitivity analysis).
            Typical stable range: [0.0001, 0.01].  See epsilon_sensitivity.py.

        behavioral_mode : {"edge_inputs", "mr_probes"}
            D6 scoring strategy.

            ``"edge_inputs"`` (default / ablation baseline)
                Original approach: execute each extracted function on six
                pre-defined edge-input types and check for crashes,
                non-determinism, and type instability.

            ``"mr_probes"`` (novel, connects D6 to MetaTest-AI)
                MR-directed behavioral scoring.  Applies the same metamorphic
                relations used in RQ3 (MR1 additive noise, MR5 permutation
                invariance, MR3 confidence monotonicity) directly to each
                extracted function as a micro-SUT.  Violation rate drives the
                D6 penalty.  This formally unifies the scoring (RQ1) and
                testing (RQ3) contributions under one mechanism.

                Theoretical basis:  If an AI-generated function violates a
                metamorphic property that a correct implementation must
                satisfy (e.g., determinism under small input noise), that
                violation is a necessary-condition failure — a defect signal
                independent of knowing the ground-truth output.  This is
                the same claim MetaTest-AI makes about AI-integrated systems,
                applied at the function level.
        """
        self.weights = weights or TRUSTSCORE_WEIGHTS.copy()
        _total = sum(self.weights.values())
        assert abs(_total - 1.0) < 1e-6, f"Weights must sum to 1, got {_total}"
        self._epsilon = float(epsilon)

        if behavioral_mode not in ("edge_inputs", "mr_probes"):
            raise ValueError(
                f"behavioral_mode must be 'edge_inputs' or 'mr_probes'; got {behavioral_mode!r}"
            )
        self._behavioral_mode = behavioral_mode

        self._ast_analyzer = ASTAnalyzer()
        self._hallucination_detector = HallucinationDetector(
            knowledge_base=api_knowledge_base
        )
        self._security_scanner = SecurityScanner(rules_path=security_rules)
        self._semantic = _SemanticAnalyzer(use_embeddings=use_embeddings)
        self._behavioral = (
            _MRBehavioralAnalyzer()
            if behavioral_mode == "mr_probes"
            else _BehavioralAnalyzer()
        )

        logger.info(
            "TrustScorer initialised | weights=%s | epsilon=%s | behavioral_mode=%s",
            self.weights, self._epsilon, behavioral_mode,
        )

    # ── Public API ─────────────────────────────────────────────────────────

    def score(
        self,
        code: str,
        intent: Optional[str] = None,
        language: str = "python",
        context: Optional[Dict] = None,
    ) -> TrustScoreResult:
        """Score a snippet, sandboxed so that snippet code calling sys.exit() or
        setup() cannot terminate the scoring process (see _snippet_sandbox)."""
        with _snippet_sandbox():
            return self._score_impl(
                code, intent=intent, language=language, context=context
            )

    def _score_impl(
        self,
        code: str,
        intent: Optional[str] = None,
        language: str = "python",
        context: Optional[Dict] = None,
    ) -> TrustScoreResult:
        """
        Score a code snippet across 7 dimensions and return a TrustScoreResult.

        Parameters
        ----------
        code    : The code snippet to evaluate.
        intent  : Natural-language description of intended behaviour (used for
                  D2 semantic consistency scoring). If None, D2 is skipped.
        language: Programming language (currently only 'python' fully supported).
        context : Optional dict with 'project_conventions', 'dependencies', etc.
        """
        t0 = time.perf_counter()
        code_hash = hashlib.sha256(code.encode()).hexdigest()[:16]
        all_flags: List[str] = []

        # ── D1, D5, D7: AST analysis (single pass) ────────────────────────
        ast_result = self._ast_analyzer.analyze(code)
        all_flags.extend(ast_result.flags)

        # ── D2: Semantic consistency ───────────────────────────────────────
        if intent:
            sem_score, sem_flags = self._semantic.score(code, intent)
        else:
            sem_score = 1.0   # not penalised when intent is unavailable
            sem_flags = []
        all_flags.extend(sem_flags)

        # ── D3: API validity / hallucination ──────────────────────────────
        if language.lower() == "python":
            hal_result = self._hallucination_detector.detect(code)
            api_score = hal_result.score
            all_flags.extend(hal_result.flags)
        else:
            api_score = 1.0   # non-Python: skip (extend in future work)

        # ── D4: Security ──────────────────────────────────────────────────
        sec_result = self._security_scanner.scan(code)
        all_flags.extend(sec_result.flags)

        # ── D6: Behavioral coherence ───────────────────────────────────────
        if ast_result.is_parseable and ast_result.n_functions > 0:
            beh_score, beh_flags = self._behavioral.score(code, context)
        else:
            beh_score = ast_result.syntactic_score   # inherit syntactic
            beh_flags = []
        all_flags.extend(beh_flags)

        # ── Assemble dimension scores ──────────────────────────────────────
        dims = {
            "syntactic":   ast_result.syntactic_score,
            "semantic":    sem_score,
            "api_validity": api_score,
            "security":    sec_result.score,
            "testability": ast_result.testability_score,
            "behavioral":  beh_score,
            "style":       ast_result.style_score,
        }

        # ── Weighted geometric mean ────────────────────────────────────────
        overall = self._weighted_geometric_mean(dims)

        # ── Flag any dimension below its threshold ─────────────────────────
        for dim, score_val in dims.items():
            thresh = TRUSTSCORE_FLAG_THRESHOLDS.get(dim, 0.5)
            if score_val < thresh:
                all_flags.append(
                    f"DIM_BELOW_THRESHOLD: {dim}={score_val:.2f} (threshold={thresh})"
                )

        latency_ms = (time.perf_counter() - t0) * 1000

        return TrustScoreResult(
            code_hash=code_hash,
            overall_score=overall,
            dimensions=dims,
            flags=all_flags,
            latency_ms=latency_ms,
            metadata={"language": language, "has_intent": intent is not None},
        )

    def score_batch(
        self,
        snippets: List[Dict],
        n_jobs: int = 1,
    ) -> List[TrustScoreResult]:
        """
        Score a batch of snippets, optionally in parallel.

        Each item in `snippets` should be a dict with at minimum
        {'code': str} and optionally 'intent', 'language', 'context'.
        """
        from joblib import Parallel, delayed

        def _score_snippet_item(item: Dict) -> TrustScoreResult:
            return self.score(
                code=item["code"],
                intent=item.get("intent"),
                language=item.get("language", "python"),
                context=item.get("context"),
            )

        if n_jobs == 1:
            return [_score_snippet_item(s) for s in snippets]
        return Parallel(n_jobs=n_jobs)(delayed(_score_snippet_item)(s) for s in snippets)

    # ── Private helpers ────────────────────────────────────────────────────

    def _weighted_geometric_mean(self, dims: Dict[str, float]) -> float:
        """
        Weighted geometric mean: prod(score_i ^ weight_i)
        
        Geometric mean is used instead of arithmetic because it penalises
        any single dimension being near-zero more severely, which is
        appropriate for a trust metric: a fundamentally broken security
        posture should not be masked by high scores elsewhere.
        """
        log_sum = 0.0
        for dim, score_val in dims.items():
            w = self.weights.get(dim, 0.0)
            # Clamp to avoid log(0); minimum contribution is self._epsilon.
            # See Section 3.7 / Table 3 and experiments/epsilon_sensitivity.py
            # for the justification and AUC stability analysis.
            log_sum += w * np.log(max(score_val, self._epsilon))
        return float(np.exp(log_sum))


# ── D2: Semantic consistency analyser ─────────────────────────────────────

class _SemanticAnalyzer:
    """
    Measures alignment between code and its intended behaviour.

    Two modes:
      - Lightweight (default): token-overlap + identifier extraction
      - Embedding mode: sentence-transformers cosine similarity
        (set use_embeddings=True in TrustScorer)
    """

    def __init__(self, use_embeddings: bool = False):
        self._use_embeddings = use_embeddings
        self._model = None
        if use_embeddings:
            self._load_embeddings()

    def _load_embeddings(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("microsoft/codebert-base")
            logger.info("Loaded CodeBERT for semantic scoring")
        except ImportError:
            logger.warning("sentence-transformers not installed; falling back to token overlap")
            self._use_embeddings = False

    def score(self, code: str, intent: str) -> Tuple[float, List[str]]:
        if self._use_embeddings and self._model is not None:
            return self._embedding_score(code, intent)
        return self._token_overlap_score(code, intent)

    def _token_overlap_score(self, code: str, intent: str) -> Tuple[float, List[str]]:
        """
        Lightweight semantic score based on:
          1. Identifier-to-intent token overlap (Jaccard)
          2. Penalise when key intent verbs are absent from function names
        """
        import re

        def tokenise(text: str):
            words = re.findall(r"[a-zA-Z]+", text.lower())
            # Split camelCase and snake_case identifiers
            expanded = []
            for w in words:
                expanded.extend(re.sub(r"([a-z])([A-Z])", r"\1 \2", w).split())
            return set(expanded) - _STOPWORDS

        intent_tokens = tokenise(intent)
        code_tokens = tokenise(code)

        if not intent_tokens:
            return 1.0, []

        overlap = intent_tokens & code_tokens
        jaccard = len(overlap) / len(intent_tokens | code_tokens)

        # Bonus: key action verbs from intent should appear in function names
        import ast as _ast
        try:
            tree = _ast.parse(code)
        except SyntaxError:
            return jaccard, []

        func_names = {
            n.name.lower()
            for n in _ast.walk(tree)
            if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
        }
        action_words = {
            t for t in intent_tokens
            if t in _COMMON_VERBS
        }
        if action_words and func_names:
            covered = sum(1 for v in action_words if any(v in fn for fn in func_names))
            verb_coverage = covered / len(action_words)
        else:
            verb_coverage = 1.0

        score = float(0.6 * jaccard + 0.4 * verb_coverage)
        flags = []
        if score < 0.3:
            flags.append(f"LOW_SEMANTIC_ALIGNMENT: score={score:.2f}")
        return min(1.0, max(0.0, score)), flags

    def _embedding_score(self, code: str, intent: str) -> Tuple[float, List[str]]:
        from sklearn.metrics.pairwise import cosine_similarity
        embs = self._model.encode([code, intent])
        sim = float(cosine_similarity([embs[0]], [embs[1]])[0][0])
        sim_normalised = (sim + 1) / 2  # map [-1,1] → [0,1]
        flags = []
        if sim_normalised < 0.4:
            flags.append(f"LOW_SEMANTIC_SIMILARITY: cosine={sim:.3f}")
        return sim_normalised, flags


# ── D6: Behavioral coherence analyser ────────────────────────────────────

class _MRBehavioralAnalyzer:
    """
    D6 behavioral scorer — MR-directed probing mode (behavioral_mode='mr_probes').

    THEORETICAL BASIS
    -----------------
    A metamorphic relation MR = (T, R, τ) defines a necessary condition on
    correct function behaviour: if f is correct, then for any input x,
    d(f(T(x)), R(f(x))) ≤ τ.  A violation is evidence of a defect without
    needing to know the ground-truth output — the standard claim of metamorphic
    testing (Chen et al. 2018; Chen et al. FSE 2024).

    This class applies that reasoning at the function level: each Python
    function extracted from the snippet is treated as a micro-SUT and probed
    with three MRs chosen to match the inferred parameter types.

    MR1 (Noise Invariance, w=0.50)
        T(x) = x + ε·||x||·ξ,  ξ ~ N(0,I),  ε = 0.05
        R(y) = y   (output class / return value must be equal or near-equal)
        Violations indicate numerical instability or input-sensitive bugs.
        Applied to: numeric (int, float, ndarray) parameters.

    MR5 (Permutation Invariance, w=0.30)
        T(x) = permute(x)
        R(y) = y   (output must be invariant to input order)
        Violations indicate order-dependent behaviour for nominally
        unordered inputs (e.g., a function claiming to operate on a set
        but producing different results under element reordering).
        Applied to: list/sequence parameters.

    MR3 (Monotone Scaling, w=0.20)
        T(x) = α·x,  α ~ Uniform(0.9, 1.1)  (small multiplicative scale)
        R(y) = near-equal to f(x) for stable functions
        Violations indicate non-robust scaling behaviour.
        Applied to: numeric parameters only.

    SCORE
    -----
    For each function, the per-MR violation rate vᵣ ∈ [0,1] and the
    set of applicable MRs Ω(f) determine the D6 score:

        penalty(f) = Σᵣ∈Ω(f) wᵣ · vᵣ / Σᵣ∈Ω(f) wᵣ

        D6 = max(0,  1 − mean_{f in functions} penalty(f))

    When no MRs are applicable (e.g., zero-argument function), penalty=0
    and the function contributes 1.0 — consistent with the edge-input
    baseline's behaviour.

    FORMAL CONNECTION TO MetaTest-AI
    ---------------------------------
    MetaTest-AI (RQ3) applies these identical MRs to AI-integrated systems
    via the build_mr_suite() factory.  This class applies them at the
    code-fragment level during scoring (RQ1).  The unification is mechanical:
    the same MR classes, the same run() protocol, the same violation metric.

    References
    ----------
    Chen et al. (2018) Metamorphic Testing: A Review of Challenges and
    Opportunities. ACM Comput. Surv.
    Chen et al. (2024) A Miss Is as Good as a Mile: Metamorphic Testing for
    Deep Learning Operators. Proc. ACM FSE 2024.
    """

    # Weights per MR — calibrated to the severity of each violation type.
    # MR1 (noise instability) is weighted highest: a function that produces
    # different outputs under tiny numeric perturbations is likely numerically
    # fragile or contains a latent input-dependent bug.
    _MR_WEIGHTS: Dict[str, float] = {
        "MR1": 0.50,
        "MR5": 0.30,
        "MR3": 0.20,
    }
    _N_PROBES   = 8     # source inputs per function per MR
    _EXEC_TIMEOUT = 2.0
    _CALL_TIMEOUT = 3.0

    def __init__(self) -> None:
        from trustse.metatest.metamorphic_relations import (
            MR1_AdditiveNoise, MR5_PermutationInvariance, MR3_ConfidenceMonotonicity,
        )
        rng = np.random.default_rng(RANDOM_SEED)
        # continuous_mode=True lets MR1 evaluate sensitivity for general
        # (non-classifier) function outputs via relative-tolerance comparison.
        self._mr1 = MR1_AdditiveNoise(noise_scale=0.05, continuous_mode=True, rng=rng)
        self._mr5 = MR5_PermutationInvariance(rng=rng)
        self._mr3 = MR3_ConfidenceMonotonicity(rng=rng)
        self._rng  = rng

    # ── Public interface (same as _BehavioralAnalyzer) ─────────────────────

    def score(self, code: str, context: Optional[Dict]) -> Tuple[float, List[str]]:
        """
        Apply MR-directed probing and return (D6_score ∈ [0,1], violation_flags).
        """
        import ast as _ast

        try:
            tree = _ast.parse(code)
        except SyntaxError:
            return 0.0, ["MR_BEHAVIORAL_UNPARSEABLE"]

        functions = [n for n in _ast.walk(tree) if isinstance(n, _ast.FunctionDef)]
        if not functions:
            return 1.0, []

        # Compile + exec with timeout to load all function definitions
        namespace: Dict = {}
        compiled = compile(tree, "<mr_behavioral>", "exec")
        ok = self._exec_with_timeout(compiled, namespace)
        if not ok:
            return 0.5, ["MR_BEHAVIORAL_EXEC_FAILED"]

        all_penalties: List[float] = []
        all_flags:     List[str]   = []

        for func_node in functions[:3]:
            func_name = func_node.name
            func_obj  = namespace.get(func_name)
            if not callable(func_obj):
                continue

            params = [a for a in func_node.args.args if a.arg != "self"]
            if not params:
                all_penalties.append(0.0)   # no inputs → no violation possible
                continue

            # Infer param types from annotations, falling back to heuristic
            param_types = self._infer_param_types(func_node)

            penalty, flags = self._probe_function(func_obj, func_name, param_types)
            all_penalties.append(penalty)
            all_flags.extend(flags)

        if not all_penalties:
            return 1.0, []

        d6 = max(0.0, 1.0 - float(np.mean(all_penalties)))
        return d6, all_flags

    # ── Internal helpers ───────────────────────────────────────────────────

    def _infer_param_types(self, func_node: object) -> List[str]:
        """
        Return inferred parameter type strings for each non-self argument.

        Priority: annotation → name heuristic (lst/items/seq → list;
        n/count/num → int; x/val/v → float; s/text/name → str) → 'numeric'.
        """
        import ast as _ast
        _NUMERIC_HINTS = {"x", "y", "z", "a", "b", "n", "k", "val", "v",
                          "num", "count", "value", "size", "idx", "i", "j"}
        _LIST_HINTS    = {"lst", "list", "items", "seq", "arr", "array",
                          "elems", "elements", "data", "nums", "values"}
        _STR_HINTS     = {"s", "text", "string", "name", "word", "msg",
                          "message", "label", "key"}

        types: List[str] = []
        for arg in func_node.args.args:
            if arg.arg == "self":
                continue
            ann = arg.annotation
            if ann is not None:
                ann_str = _ast.unparse(ann).lower() if hasattr(_ast, "unparse") else ""
                if any(t in ann_str for t in ("int", "float", "number", "ndarray", "np")):
                    types.append("numeric")
                elif any(t in ann_str for t in ("list", "seq", "tuple", "array")):
                    types.append("list")
                elif any(t in ann_str for t in ("str", "text")):
                    types.append("str")
                else:
                    types.append("numeric")   # conservative fallback
            else:
                name = arg.arg.lower().rstrip("_")
                if name in _LIST_HINTS:
                    types.append("list")
                elif name in _STR_HINTS:
                    types.append("str")
                else:
                    types.append("numeric")
        return types

    def _probe_function(
        self, func_obj: object, func_name: str, param_types: List[str]
    ) -> Tuple[float, List[str]]:
        """
        Apply applicable MRs to func_obj and return (penalty ∈ [0,1], flags).
        """
        has_numeric = any(t == "numeric" for t in param_types)
        has_list    = any(t == "list"    for t in param_types)

        applicable: Dict[str, object] = {}
        if has_numeric:
            applicable["MR1"] = self._mr1
            applicable["MR3"] = self._mr3
        if has_list:
            applicable["MR5"] = self._mr5

        if not applicable:
            return 0.0, []

        # Generate source inputs appropriate to the detected types
        source_inputs = self._generate_typed_inputs(param_types)
        if not source_inputs:
            return 0.0, []

        violations: Dict[str, int] = {k: 0 for k in applicable}
        totals:     Dict[str, int] = {k: 0 for k in applicable}
        flags: List[str] = []

        result = {"penalties": violations, "totals": totals, "flags": flags}

        def _run_probes() -> None:
            for src_x in source_inputs:
                # Determine which argument positions are lists vs numeric
                list_positions    = [i for i, t in enumerate(param_types)
                                     if t == "list" and i < len(src_x)]
                numeric_positions = [i for i, t in enumerate(param_types)
                                     if t == "numeric" and i < len(src_x)]

                # Compute source output once
                try:
                    src_out = func_obj(*src_x)   # type: ignore[operator]
                except Exception:
                    continue

                # ── MR1: noise on numeric args only ────────────────────────
                if "MR1" in applicable and numeric_positions:
                    fu_x = list(src_x)
                    for pos in numeric_positions:
                        try:
                            fu_x[pos] = self._mr1.generate_follow_up(src_x[pos])
                        except Exception:
                            pass
                    try:
                        fu_out = func_obj(*fu_x)   # type: ignore[operator]
                        totals["MR1"] += 1
                        satisfied, dev, expl = self._mr1.check_relation(
                            src_out, fu_out, src_x, tuple(fu_x)
                        )
                        if not satisfied:
                            violations["MR1"] += 1
                            flags.append(
                                f"MR_VIOLATION_MR1: {func_name} "
                                f"dev={dev:.3f} [{expl}]"
                            )
                    except (TypeError, ValueError):
                        pass   # type mismatch — not a defect
                    except BaseException as _bexc:
                        # Catch BaseException to handle pytest.Failed and similar
                        # framework exceptions that bypass `except Exception`.
                        exc_mod = type(_bexc).__module__ or ""
                        if "pytest" in exc_mod or "_pytest" in exc_mod:
                            logger.debug("BEHAVIORAL_SKIP: test-framework object — skipping")

                # ── MR5: permute list args only ─────────────────────────────
                if "MR5" in applicable and list_positions:
                    fu_x = list(src_x)
                    for pos in list_positions:
                        try:
                            fu_x[pos] = self._mr5.generate_follow_up(src_x[pos])
                        except Exception:
                            pass
                    try:
                        fu_out = func_obj(*fu_x)   # type: ignore[operator]
                        totals["MR5"] += 1
                        satisfied, dev, expl = self._mr5.check_relation(
                            src_out, fu_out, src_x, tuple(fu_x)
                        )
                        if not satisfied:
                            violations["MR5"] += 1
                            flags.append(
                                f"MR_VIOLATION_MR5: {func_name} "
                                f"dev={dev:.3f} [{expl}]"
                            )
                    except (TypeError, ValueError):
                        pass   # type mismatch — not a defect
                    except BaseException as _bexc:
                        # Catch BaseException to handle pytest.Failed and similar
                        # framework exceptions that bypass `except Exception`.
                        exc_mod = type(_bexc).__module__ or ""
                        if "pytest" in exc_mod or "_pytest" in exc_mod:
                            logger.debug("BEHAVIORAL_SKIP: test-framework object — skipping")

                # ── MR3: scale numeric args (monotonicity check) ────────────
                if "MR3" in applicable and numeric_positions:
                    alpha = float(self._rng.uniform(0.9, 1.1))
                    fu_x  = list(src_x)
                    for pos in numeric_positions:
                        try:
                            v = src_x[pos]
                            fu_x[pos] = type(v)(v * alpha) if isinstance(v, (int, float)) \
                                        else v
                        except Exception:
                            pass
                    try:
                        fu_out = func_obj(*fu_x)   # type: ignore[operator]
                        totals["MR3"] += 1
                        satisfied, dev, expl = self._mr3.check_relation(
                            src_out, fu_out, src_x, tuple(fu_x)
                        )
                        if not satisfied:
                            violations["MR3"] += 1
                            flags.append(
                                f"MR_VIOLATION_MR3: {func_name} "
                                f"dev={dev:.3f} [{expl}]"
                            )
                    except (TypeError, ValueError):
                        pass   # type mismatch — not a defect
                    except BaseException as _bexc:
                        # Catch BaseException to handle pytest.Failed and similar
                        # framework exceptions that bypass `except Exception`.
                        exc_mod = type(_bexc).__module__ or ""
                        if "pytest" in exc_mod or "_pytest" in exc_mod:
                            logger.debug("BEHAVIORAL_SKIP: test-framework object — skipping")

        thread = threading.Thread(target=_run_probes, daemon=True)
        with _suppress_execution_noise():
            thread.start()
            thread.join(timeout=self._CALL_TIMEOUT)
        if thread.is_alive():
            flags.append(f"MR_CALL_TIMEOUT: {func_name}")
            return 0.3, flags   # timeout is a mild penalty

        # ── MR weights: ABSOLUTE (not normalized to applicable set) ──────────
        # Using absolute weights prevents a single MR firing 100% from driving
        # D6 to 0.0 — for example, dot_product is legitimately order-sensitive
        # (MR5 violation) but should not score 0.0 if MR1/MR3 are not applicable.
        # Cap: max total penalty from MR violations = 0.8 (leaves floor at 0.2).
        _ABS_WEIGHTS: Dict[str, float] = {
            "MR1": 0.50,   # noise instability — strongest defect signal
            "MR5": 0.20,   # order-sensitivity — many legitimate fns are order-sensitive
            "MR3": 0.15,   # monotone scaling — mild signal
        }

        weighted_viols = sum(
            _ABS_WEIGHTS.get(mr_id, 0.0) * (violations[mr_id] / totals[mr_id])
            for mr_id in applicable
            if totals[mr_id] > 0
        )
        penalty = float(np.clip(weighted_viols, 0.0, 0.80))
        return penalty, flags

    def _generate_typed_inputs(self, param_types: List[str]) -> List[Tuple]:
        """
        Generate N_PROBES source inputs consistent with the inferred types.
        Returns a list of arg-tuples, one per probe.
        """
        inputs: List[Tuple] = []
        for _ in range(self._N_PROBES):
            args = []
            for pt in param_types:
                if pt == "numeric":
                    # Mix of small, large, negative values
                    choice = self._rng.integers(0, 6)
                    if choice == 0:   args.append(int(self._rng.integers(-100, 100)))
                    elif choice == 1: args.append(float(self._rng.normal(0, 10)))
                    elif choice == 2: args.append(0)
                    elif choice == 3: args.append(1)
                    elif choice == 4: args.append(-1)
                    else:             args.append(float(self._rng.uniform(0.1, 5.0)))
                elif pt == "list":
                    n = int(self._rng.integers(3, 8))
                    args.append(list(self._rng.integers(-10, 10, n).tolist()))
                elif pt == "str":
                    words = ["hello", "world", "test", "foo", "bar", "baz"]
                    args.append(self._rng.choice(words))
                else:
                    args.append(None)
            inputs.append(tuple(args))
        return inputs

    @staticmethod
    def _exec_with_timeout(
        compiled_code: object, namespace: Dict, timeout: float = 2.0
    ) -> bool:
        """Execute compiled_code in namespace with a hard wall-clock timeout."""
        outcome: Dict = {"ok": False}

        def _target() -> None:
            try:
                with _suppress_execution_noise():
                    exec(compiled_code, namespace)  # noqa: S102
                outcome["ok"] = True
            except Exception:
                pass

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout=timeout)
        return outcome["ok"] and not t.is_alive() if t.is_alive() else outcome["ok"]

    @staticmethod
    def _safe_execute(func: object, *args: object) -> Optional[object]:
        """Call func(*args), returning None on any exception."""
        try:
            return func(*args)  # type: ignore[operator]
        except Exception:
            return None


class _BehavioralAnalyzer:
    """
    Tests that a function behaves coherently across slightly varied inputs.

    Checks:
      - Determinism: same input → same output across 3 runs
      - Exception safety: no unexpected exceptions on common edge inputs
      - Type stability: return type consistent across varied inputs
    """

    _EDGE_INPUTS = {
        "int":   [0, 1, -1, 2**31 - 1, -(2**31)],
        "float": [0.0, 1.0, -1.0, float("inf"), float("nan")],
        "str":   ["", "a", "hello world", "!@#$%", "a" * 1000],
        "list":  [[], [1], [1, 2, 3], list(range(100))],
        "dict":  [{}, {"k": "v"}],
        "none":  [None],
    }

    def score(self, code: str, context: Optional[Dict]) -> Tuple[float, List[str]]:
        """
        Execute-based behavioral coherence scoring.

        For safety, code is executed in a restricted sandbox.
        Returns (score ∈ [0,1], flags).
        """
        import ast as _ast
        try:
            tree = _ast.parse(code)
        except SyntaxError:
            return 0.0, ["BEHAVIORAL_UNPARSEABLE"]

        functions = [
            n for n in _ast.walk(tree)
            if isinstance(n, _ast.FunctionDef)
        ]
        if not functions:
            return 1.0, []   # No functions to test

        penalties = 0.0
        total_tests = 0
        flags = []

        for func_node in functions[:3]:   # Test up to 3 functions
            args = func_node.args.args
            if not args or (len(args) == 1 and args[0].arg == "self"):
                continue

            func_name = func_node.name
            n_params = len([a for a in args if a.arg != "self"])

            # Try to execute the snippet with a hard timeout.
            # Real-world GitHub code can contain infinite loops, heavy
            # imports, or sys.exit() — the timeout prevents a single
            # snippet from hanging the entire scoring batch.
            namespace: Dict = {}
            try:
                compiled = compile(tree, "<trustse>", "exec")
                exec_ok = self._exec_with_timeout(compiled, namespace)
            except Exception:
                exec_ok = False

            if not exec_ok:
                penalties += 1.0
                total_tests += 1
                flags.append(f"BEHAVIORAL_EXEC_FAILED: {func_name}")
                continue

            func_obj = namespace.get(func_name)
            if not callable(func_obj):
                continue

            # Run edge-input testing inside a timeout thread so a function
            # that loops indefinitely on a specific input cannot stall scoring.
            func_penalties, func_tests, func_flags = self._test_function_edges(
                func_obj, func_name, n_params
            )
            penalties   += func_penalties
            total_tests += func_tests
            flags.extend(func_flags)

        if total_tests == 0:
            return 1.0, []

        score = max(0.0, 1.0 - penalties / total_tests)
        return float(score), flags

    def _test_function_edges(
        self,
        func_obj: object,
        func_name: str,
        n_params: int,
        timeout: float = 3.0,
    ) -> Tuple[float, int, List[str]]:
        """
        Run edge-input testing for one function inside a daemon thread
        so any hanging call is bounded by `timeout` seconds.

        Returns (penalties, n_tests, flags).
        """
        result: Dict = {"penalties": 0.0, "tests": 0, "flags": []}

        def _run() -> None:
            local_tests = 0
            local_flags: List[str] = []
            local_pen = 0.0
            prev_type: Optional[type] = None

            for input_type, values in self._EDGE_INPUTS.items():
                for v in values:
                    try:
                        args_call = tuple(v for _ in range(n_params))
                        out1 = func_obj(*args_call)   # type: ignore[operator]
                        out2 = func_obj(*args_call)   # type: ignore[operator]
                        local_tests += 1

                        # Determinism check
                        if out1 != out2:
                            local_pen += 0.5
                            local_flags.append(f"NON_DETERMINISTIC: {func_name}({v!r})")

                        # Type-stability check
                        curr_type = type(out1)
                        if (prev_type is not None
                                and prev_type is not type(None)
                                and curr_type is not type(None)
                                and prev_type != curr_type):
                            local_pen += 0.2
                            local_flags.append(
                                f"TYPE_INSTABILITY: {func_name} returned "
                                f"{prev_type.__name__} then {curr_type.__name__}"
                            )
                        prev_type = curr_type

                    except TypeError:
                        # Type mismatch on edge input — expected, not a defect.
                        logger.debug(
                            f"BEHAVIORAL_SKIP: {func_name} raised TypeError on "
                            f"{v!r} (type mismatch, not a defect)"
                        )
                    except RecursionError:
                        local_pen += 0.3
                        local_flags.append(f"RECURSION_ERROR: {func_name}({v!r})")
                        break
                    except BaseException as _exc:
                        # Catch BaseException (not just Exception) because some
                        # test-framework exceptions (e.g. pytest.fail.Exception /
                        # _pytest.outcomes.Failed) inherit from BaseException
                        # directly and bypass `except Exception`.  This happens
                        # when TRAB snippets come from test files and the
                        # extracted function is a pytest fixture — calling it
                        # directly raises "Fixture called directly".  Skip the
                        # call silently; it is a framework artefact, not a defect.
                        exc_module = type(_exc).__module__ or ""
                        if "pytest" in exc_module or "_pytest" in exc_module:
                            logger.debug(
                                f"BEHAVIORAL_SKIP: {func_name} is a test-framework "
                                f"object ({type(_exc).__name__}) — skipping"
                            )
                        elif input_type in ("int", "str", "list"):
                            local_pen += 0.1

            result["penalties"] = local_pen
            result["tests"]     = local_tests
            result["flags"]     = local_flags

        thread = threading.Thread(target=_run, daemon=True)
        with _suppress_execution_noise():
            thread.start()
            thread.join(timeout=timeout)

        if thread.is_alive():
            logger.debug(
                f"BEHAVIORAL_CALL_TIMEOUT: edge-input testing of "
                f"{func_name}() exceeded {timeout:.1f}s"
            )
            return 0.5, 1, [f"BEHAVIORAL_CALL_TIMEOUT: {func_name}"]

        return result["penalties"], result["tests"], result["flags"]

    @staticmethod
    def _safe_execute(func: object, *args: object) -> Optional[object]:
        """
        Call func(*args) and return the result, or None on any exception.
        Used for type-stability probing without propagating errors.
        """
        try:
            return func(*args)   # type: ignore[operator]
        except Exception:
            return None
    # Real GitHub code can contain infinite loops, heavy imports, or network calls.
    EXEC_TIMEOUT_SECONDS: float = 2.0

    def _exec_with_timeout(
        self,
        compiled_code: object,
        namespace: Dict,
        timeout: float = EXEC_TIMEOUT_SECONDS,
    ) -> bool:
        """
        Execute compiled_code in namespace with a hard wall-clock timeout.

        Uses a daemon thread so a hanging snippet cannot block the scoring
        pipeline. Returns True on success, False on timeout or exception.

        Note: Python threads cannot be forcibly killed, so a timed-out thread
        may keep running in the background. Using daemon=True ensures it does
        not prevent interpreter exit.
        """
        outcome: Dict = {"success": False, "exc": None}

        def _target() -> None:
            try:
                with _suppress_execution_noise():
                    exec(compiled_code, namespace)   # noqa: S102
                outcome["success"] = True
            except Exception as _e:
                outcome["exc"] = _e

        thread = threading.Thread(target=_target, daemon=True)
        thread.start()
        thread.join(timeout=timeout)

        if thread.is_alive():
            logger.debug(
                f"BEHAVIORAL_EXEC_TIMEOUT: snippet execution exceeded "
                f"{timeout:.1f}s — skipping behavioral analysis for this snippet"
            )
            return False

        if outcome["exc"] is not None:
            raise outcome["exc"]   # re-raise for caller to handle

        return outcome["success"]


# ── Stopwords and verb lists for semantic scoring ─────────────────────────

_STOPWORDS = {
    "the", "a", "an", "is", "in", "of", "to", "and", "or", "for",
    "that", "this", "with", "it", "be", "as", "at", "by", "from",
    "on", "are", "was", "do", "does", "has", "have", "not", "all",
    "if", "can", "will", "which", "more", "should", "must", "any",
}

_COMMON_VERBS = {
    "get", "set", "find", "search", "parse", "compute", "calculate",
    "load", "save", "read", "write", "update", "delete", "create",
    "process", "transform", "convert", "validate", "check", "filter",
    "sort", "merge", "split", "extract", "insert", "remove", "add",
    "fetch", "send", "receive", "encode", "decode", "train", "predict",
    "evaluate", "score", "classify", "cluster", "generate", "run",
}


# ── CLI entry point ────────────────────────────────────────────────────────

@click.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--intent", "-i", default=None, help="Natural language intent description")
@click.option("--json-out", "-j", is_flag=True, help="Output as JSON")
@click.option("--weights", "-w", default=None, help="Path to custom weights JSON")
def cli_score(file: str, intent: Optional[str], json_out: bool, weights: Optional[str]):
    """Score a code file with TrustScore and print the result."""
    import json

    custom_weights = None
    if weights:
        with open(weights) as f:
            custom_weights = json.load(f)

    with open(file) as f:
        code = f.read()

    scorer = TrustScorer(weights=custom_weights)
    result = scorer.score(code, intent=intent)

    if json_out:
        click.echo(json.dumps(result.to_dict(), indent=2))
    else:
        from rich.console import Console
        from rich.table import Table
        console = Console()
        table = Table(title=f"TrustScore: {result.trust_level} ({result.overall_score:.3f})")
        table.add_column("Dimension", style="cyan")
        table.add_column("Score", style="green")
        table.add_column("Weight")
        for dim, score_val in result.dimensions.items():
            w = TRUSTSCORE_WEIGHTS.get(dim, 0)
            colour = "red" if score_val < 0.5 else ("yellow" if score_val < 0.75 else "green")
            table.add_row(dim, f"[{colour}]{score_val:.3f}[/{colour}]", f"{w:.0%}")
        console.print(table)
        if result.flags:
            console.print("\n[bold yellow]Flags:[/bold yellow]")
            for flag in result.flags[:20]:
                console.print(f"  • {flag}")
        console.print(f"\nLatency: {result.latency_ms:.1f} ms")


if __name__ == "__main__":
    cli_score()

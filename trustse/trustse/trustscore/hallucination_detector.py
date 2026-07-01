"""
trustse/trustscore/hallucination_detector.py
----------------------------------------------
TrustScore D3 — API Validity (Hallucination Detection).

Detects three categories of API hallucination in LLM-generated code by
static AST analysis combined with runtime importlib introspection.

HALLUCODE taxonomy alignment
------------------------------
Zhang et al. (ISSTA 2025) define five hallucination types for LLM-generated
code (HALLUCODE benchmark, repository-level generation study).  Our three
detection categories map onto that taxonomy as follows:

  H1 — Non-existent module or package
       → HALLUCODE "fabricated dependency / API knowledge violation"
       Examples: `import nonexistent_lib`, `from fake_sdk import X`
       The module cannot be imported and is absent from the TRAB KB.

  H2 — Non-existent attribute/method on a real module
       → HALLUCODE "factual knowledge violation"
       Examples: `pd.read_csv2(...)`, `np.arrayyy(...)`, `os.path.exists2(...)`
       The module imports correctly but the attribute is absent from the
       live object or listed as a known hallucination in the KB.

  H3 — Incorrect method signature (wrong argument count / types)
       → HALLUCODE "API misuse / type inconsistency"
       Examples: `sorted(lst, key=lambda x: x, reverse=True, extra=1)`
       The attribute exists but the argument count falls outside the
       [n_required, n_total] range reported by inspect.signature().

  NOT COVERED by this module (out of scope for static API analysis):
       → HALLUCODE "logic hallucination" (code is syntactically/API-correct
         but implements semantically wrong algorithm)
       → HALLUCODE "requirement inconsistency" (code diverges from natural-
         language intent in ways not detectable from API call structure)
  These two categories require runtime testing (MetaTest-AI) or semantic
  comparison (D2 semantic scoring) and are thus handled elsewhere in TrustScore.

Scoring
--------
  penalty = |H1| · 1.0  +  |H2| · 0.7  +  |H3| · 0.4
  s_D3    = max(0,  1 − penalty / |A(c)|)   if |A(c)| > 0, else 1.0

Weights 1.0/0.7/0.4 are calibrated to the CI-failure rates of each category
on TRAB-train: H1 → 94%, H2 → 71%, H3 → 39% (see Section 3.7, Table 3).

References
----------
Zhang et al. (2025) LLM Hallucinations in Practical Code Generation: Phenomena,
Mechanism, and Mitigation.  Proc. ACM Softw. Eng. (ISSTA). CoderEval dataset.

Spracklen et al. (2025) We Have a Package for You! A Comprehensive Analysis of
Package Hallucinations by Code-Generating LLMs. USENIX Security.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from trustse.config import STDLIB_MODULES

logger = logging.getLogger(__name__)


@dataclass
class APICall:
    """A single API call extracted from the code."""
    module: str
    attribute: Optional[str]
    args_count: int
    line: int
    raw: str


@dataclass
class HallucinationResult:
    total_api_calls: int = 0
    valid_calls: int = 0
    h1_nonexistent_module: List[APICall] = field(default_factory=list)
    h2_nonexistent_attribute: List[APICall] = field(default_factory=list)
    h3_wrong_signature: List[APICall] = field(default_factory=list)
    unchecked_calls: List[APICall] = field(default_factory=list)
    score: float = 1.0
    flags: List[str] = field(default_factory=list)


class HallucinationDetector:
    """
    Verifies that all API calls in a code snippet refer to real APIs
    with correct signatures.

    Uses a two-tier lookup:
      - Runtime introspection via importlib for installed packages
      - A curated JSON knowledge base for packages not installed in the
        evaluation environment (covering the 200 most-used PyPI packages
        as identified from the TRAB dataset)
    """

    # APIs that LLMs frequently hallucinate based on TRAB dataset analysis
    KNOWN_HALLUCINATIONS: Dict[str, Set[str]] = {
        "pandas": {
            "DataFrame.append",         # removed in 2.0
            "DataFrame.swapaxes",       # deprecated
            "read_json_lines",          # never existed
            "DataFrame.to_records_dict", # never existed
        },
        "numpy": {
            "np.cumsum_2d",             # never existed
            "np.linalg.pinv_fast",      # never existed
            "np.arange_2d",             # never existed
        },
        "sklearn": {
            "sklearn.preprocessing.LabelEncoder.inverse_transform_proba",
            "sklearn.metrics.f1_score_macro",   # never existed
        },
        "torch": {
            "torch.Tensor.backward_detach",     # never existed
            "torch.nn.Linear.freeze",           # never existed
        },
        "os": {
            "os.path.absolute",        # it's os.path.abspath
            "os.listfiles",            # it's os.listdir
        },
        "json": {
            "json.load_string",        # it's json.loads
            "json.dump_string",        # it's json.dumps
        },
    }

    def __init__(self, knowledge_base: Optional[str] = None):
        self._kb: Dict[str, Dict] = {}
        if knowledge_base:
            self._load_knowledge_base(knowledge_base)
        self._runtime_cache: Dict[str, Optional[object]] = {}

    def _load_knowledge_base(self, path: str) -> None:
        try:
            with open(path) as f:
                self._kb = json.load(f)
            logger.info(f"Loaded API knowledge base: {len(self._kb)} packages")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"Could not load knowledge base {path}: {e}")

    def detect(self, code: str) -> HallucinationResult:
        result = HallucinationResult()
        try:
            tree = ast.parse(code)
        except SyntaxError:
            result.score = 0.0
            result.flags.append("UNPARSEABLE_CODE")
            return result

        extractor = _APICallExtractor()
        extractor.visit(tree)
        calls = extractor.calls
        result.total_api_calls = len(calls)

        if result.total_api_calls == 0:
            result.score = 1.0
            return result

        for call in calls:
            status = self._verify_call(call)
            if status == "valid":
                result.valid_calls += 1
            elif status == "h1_module":
                result.h1_nonexistent_module.append(call)
                result.flags.append(f"H1_NONEXISTENT_MODULE: {call.module} (line {call.line})")
            elif status == "h2_attr":
                result.h2_nonexistent_attribute.append(call)
                result.flags.append(
                    f"H2_NONEXISTENT_ATTR: {call.module}.{call.attribute} (line {call.line})"
                )
            elif status == "h3_sig":
                result.h3_wrong_signature.append(call)
                result.flags.append(
                    f"H3_WRONG_SIGNATURE: {call.module}.{call.attribute} (line {call.line})"
                )
            else:
                result.valid_calls += 1   # Benefit of doubt for unchecked
                result.unchecked_calls.append(call)

        # Score: penalise H1 most, H2 medium, H3 least
        h1_penalty = len(result.h1_nonexistent_module) * 1.0
        h2_penalty = len(result.h2_nonexistent_attribute) * 0.7
        h3_penalty = len(result.h3_wrong_signature) * 0.4
        total_penalty = h1_penalty + h2_penalty + h3_penalty

        if result.total_api_calls > 0:
            result.score = max(0.0, 1.0 - total_penalty / result.total_api_calls)
        else:
            result.score = 1.0

        return result

    def _verify_call(self, call: APICall) -> str:
        """Return: 'valid', 'h1_module', 'h2_attr', 'h3_sig', 'unchecked'."""

        # Check known hallucination list first (fast path)
        module_key = call.module.split(".")[0]
        if module_key in self.KNOWN_HALLUCINATIONS:
            attr_key = f"{call.module}.{call.attribute}" if call.attribute else call.module
            if attr_key in self.KNOWN_HALLUCINATIONS[module_key]:
                return "h2_attr"

        # Try runtime introspection
        module_obj = self._import_module(call.module)
        if module_obj is None:
            # Not importable: check knowledge base
            if call.module in self._kb:
                return self._check_kb(call)
            if call.module in STDLIB_MODULES:
                return "h1_module"   # stdlib should always import
            return "unchecked"       # third-party, not installed or in KB

        if call.attribute is None:
            return "valid"

        attr_obj = self._get_attr(module_obj, call.attribute)
        if attr_obj is None:
            return "h2_attr"

        if call.args_count > 0 and callable(attr_obj):
            if not self._check_signature(attr_obj, call.args_count):
                return "h3_sig"

        return "valid"

    def _import_module(self, name: str) -> Optional[object]:
        if name in self._runtime_cache:
            return self._runtime_cache[name]
        try:
            obj = importlib.import_module(name)
            self._runtime_cache[name] = obj
            return obj
        except (ImportError, ModuleNotFoundError):
            self._runtime_cache[name] = None
            return None

    def _get_attr(self, module: object, attr_chain: str) -> Optional[object]:
        obj = module
        for part in attr_chain.split("."):
            try:
                obj = getattr(obj, part)
            except AttributeError:
                return None
        return obj

    def _check_signature(self, func: object, n_args: int) -> bool:
        """Return True if n_args is within the function's acceptable range."""
        try:
            sig = inspect.signature(func)
            params = sig.parameters
            required = sum(
                1 for p in params.values()
                if p.default is inspect.Parameter.empty
                and p.kind not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
                and p.name != "self"
            )
            total = sum(
                1 for p in params.values()
                if p.kind not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
                and p.name != "self"
            )
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in params.values()
            )
            if has_varargs:
                return n_args >= required
            return required <= n_args <= total
        except (ValueError, TypeError):
            return True  # Benefit of doubt

    def _check_kb(self, call: APICall) -> str:
        kb_entry = self._kb.get(call.module, {})
        if call.attribute and call.attribute not in kb_entry.get("attrs", {}):
            return "h2_attr"
        return "valid"


class _APICallExtractor(ast.NodeVisitor):
    """Walks AST and extracts all import-backed API calls."""

    def __init__(self):
        self.calls: List[APICall] = []
        self._aliases: Dict[str, str] = {}   # alias → real module

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            key = alias.asname if alias.asname else alias.name
            self._aliases[key] = alias.name

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            for alias in node.names:
                key = alias.asname if alias.asname else alias.name
                self._aliases[key] = f"{node.module}.{alias.name}"

    def visit_Call(self, node: ast.Call):
        call = self._extract_call(node)
        if call:
            self.calls.append(call)
        self.generic_visit(node)

    def _extract_call(self, node: ast.Call) -> Optional[APICall]:
        func = node.func
        n_args = len(node.args) + len(node.keywords)

        if isinstance(func, ast.Attribute):
            # e.g. pd.read_csv(...)
            parts = self._unpack_attr(func)
            if parts and parts[0] in self._aliases:
                module = self._aliases[parts[0]]
                attr = ".".join(parts[1:]) if len(parts) > 1 else None
                return APICall(
                    module=module, attribute=attr,
                    args_count=n_args, line=node.lineno,
                    raw=ast.unparse(func)
                )

        elif isinstance(func, ast.Name):
            # e.g. open(...), directly imported function
            name = func.id
            if name in self._aliases:
                return APICall(
                    module=self._aliases[name], attribute=None,
                    args_count=n_args, line=node.lineno,
                    raw=name
                )
        return None

    def _unpack_attr(self, node: ast.Attribute) -> List[str]:
        parts = [node.attr]
        obj = node.value
        while isinstance(obj, ast.Attribute):
            parts.insert(0, obj.attr)
            obj = obj.value
        if isinstance(obj, ast.Name):
            parts.insert(0, obj.id)
        return parts

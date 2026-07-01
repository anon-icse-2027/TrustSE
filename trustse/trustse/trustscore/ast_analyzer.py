"""
trustse/trustscore/ast_analyzer.py
------------------------------------
AST-based structural analysis of code snippets.

Covers three TrustScore dimensions:
  D1 - Syntactic correctness (parseable, well-formed)
  D5 - Testability (cyclomatic complexity, branch count)
  D7 - Style conformance (naming, docstrings, PEP-8 proxies)
"""

from __future__ import annotations

import ast
import re
import textwrap
import tokenize
import io
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from radon.complexity import cc_visit
from radon.metrics import h_visit, mi_visit


@dataclass
class ASTAnalysisResult:
    # D1 - Syntactic correctness
    is_parseable: bool = False
    syntax_error: Optional[str] = None
    n_statements: int = 0
    n_functions: int = 0
    n_classes: int = 0

    # D5 - Testability
    cyclomatic_complexity: float = 0.0
    n_branches: int = 0
    n_loops: int = 0
    max_nesting_depth: int = 0
    avg_function_length: float = 0.0
    halstead_volume: float = 0.0
    maintainability_index: float = 0.0

    # D7 - Style
    has_module_docstring: bool = False
    functions_with_docstring: int = 0
    functions_total: int = 0
    n_type_annotations: int = 0
    naming_violations: int = 0  # non-snake_case names
    magic_numbers: int = 0       # unnamed literals
    avg_line_length: float = 0.0
    n_long_lines: int = 0        # > 88 chars (Black default)

    # Derived scores [0, 1]
    syntactic_score: float = 0.0
    testability_score: float = 0.0
    style_score: float = 0.0

    flags: List[str] = field(default_factory=list)


class ASTAnalyzer:
    """
    Parses and analyzes Python code at the AST level.

    Uses radon for complexity metrics and a custom AST visitor
    for structural properties.
    """

    MAX_ACCEPTABLE_COMPLEXITY = 10   # McCabe threshold
    MAX_NESTING_DEPTH = 5
    MAX_FUNCTION_LENGTH = 50         # statements
    MAX_LINE_LENGTH = 88

    def analyze(self, code: str) -> ASTAnalysisResult:
        """
        Parse and structurally analyse a Python code snippet.

        Performs a single AST traversal to extract all three TrustScore
        dimension groups: syntactic (D1), testability (D5), and style (D7).

        Parameters
        ----------
        code : str
            Raw Python source code. Leading whitespace is normalised via
            textwrap.dedent before parsing.

        Returns
        -------
        ASTAnalysisResult
            Populated result with per-dimension sub-scores and human-readable
            flags for any dimension that falls below its threshold.
        """
        result = ASTAnalysisResult()
        code = textwrap.dedent(code)

        # ── D1: Parse ──────────────────────────────────────────────────────
        try:
            tree = ast.parse(code)
            result.is_parseable = True
        except SyntaxError as e:
            result.is_parseable = False
            result.syntax_error = f"{e.msg} (line {e.lineno})"
            result.syntactic_score = 0.0
            result.flags.append(f"SYNTAX_ERROR: {result.syntax_error}")
            return result

        visitor = ASTStructuralVisitor()
        visitor.visit(tree)

        result.n_statements = visitor.n_statements
        result.n_functions = visitor.n_functions
        result.n_classes = visitor.n_classes
        result.n_branches = visitor.n_branches
        result.n_loops = visitor.n_loops
        result.max_nesting_depth = visitor.max_depth
        result.n_type_annotations = visitor.n_annotations
        result.naming_violations = visitor.naming_violations
        result.magic_numbers = visitor.magic_numbers
        result.functions_with_docstring = visitor.funcs_with_docstring
        result.functions_total = visitor.n_functions
        result.has_module_docstring = visitor.has_module_docstring

        # ── D5: Complexity (radon) ─────────────────────────────────────────
        try:
            cc_results = cc_visit(code)
            if cc_results:
                complexities = [r.complexity for r in cc_results]
                result.cyclomatic_complexity = sum(complexities) / len(complexities)
                avg_lengths = [getattr(r, "length", 10) for r in cc_results]
                result.avg_function_length = sum(avg_lengths) / len(avg_lengths)
            else:
                result.cyclomatic_complexity = 1.0

            h = h_visit(code)
            result.halstead_volume = h.total.volume if h else 0.0

            mi = mi_visit(code, multi=True)
            result.maintainability_index = float(mi) if mi else 100.0
        except Exception:
            result.cyclomatic_complexity = 1.0

        # ── D7: Style ──────────────────────────────────────────────────────
        lines = code.splitlines()
        if lines:
            lengths = [len(l) for l in lines]
            result.avg_line_length = sum(lengths) / len(lengths)
            result.n_long_lines = sum(1 for l in lengths if l > self.MAX_LINE_LENGTH)

        # ── Compute sub-scores ────────────────────────────────────────────
        result.syntactic_score = self._syntactic_score(result)
        result.testability_score = self._testability_score(result)
        result.style_score = self._style_score(result)
        result.flags.extend(self._collect_flags(result))

        return result

    # ── Scoring helpers ────────────────────────────────────────────────────

    def _syntactic_score(self, r: ASTAnalysisResult) -> float:
        if not r.is_parseable:
            return 0.0
        # Code with functions/classes counts as non-trivial even if
        # the statement counter didn't increment for them
        if r.n_statements == 0 and r.n_functions == 0 and r.n_classes == 0:
            return 0.5   # Truly empty code
        return 1.0

    def _testability_score(self, r: ASTAnalysisResult) -> float:
        if not r.is_parseable:
            return 0.0

        # Penalise high complexity
        cc = r.cyclomatic_complexity
        cc_score = max(0.0, 1.0 - max(0.0, cc - 1) / self.MAX_ACCEPTABLE_COMPLEXITY)

        # Penalise deep nesting
        depth_score = max(0.0, 1.0 - max(0.0, r.max_nesting_depth - 2) / self.MAX_NESTING_DEPTH)

        # Penalise very long functions
        len_score = max(0.0, 1.0 - max(0.0, r.avg_function_length - 20) / self.MAX_FUNCTION_LENGTH)

        # Maintainability index (radon: 0–100, ≥20 is acceptable)
        mi_score = min(1.0, max(0.0, r.maintainability_index / 100.0))

        return float(0.35 * cc_score + 0.25 * depth_score + 0.20 * len_score + 0.20 * mi_score)

    def _style_score(self, r: ASTAnalysisResult) -> float:
        if not r.is_parseable:
            return 0.0

        score = 1.0

        # Docstring coverage
        if r.functions_total > 0:
            doc_ratio = r.functions_with_docstring / r.functions_total
            score *= (0.5 + 0.5 * doc_ratio)

        # Naming conventions (up to 20% penalty)
        if r.naming_violations > 0:
            score *= max(0.8, 1.0 - r.naming_violations * 0.05)

        # Magic numbers (up to 15% penalty)
        if r.magic_numbers > 3:
            score *= max(0.85, 1.0 - (r.magic_numbers - 3) * 0.03)

        # Line length
        if r.n_long_lines > 0:
            total_lines = max(1, r.n_statements * 2)
            long_ratio = r.n_long_lines / total_lines
            score *= max(0.8, 1.0 - long_ratio * 0.5)

        # Type annotation bonus
        if r.n_type_annotations > 0:
            score = min(1.0, score * 1.05)

        return float(min(1.0, max(0.0, score)))

    def _collect_flags(self, r: ASTAnalysisResult) -> List[str]:
        flags = []
        if r.cyclomatic_complexity > self.MAX_ACCEPTABLE_COMPLEXITY:
            flags.append(f"HIGH_COMPLEXITY: CC={r.cyclomatic_complexity:.1f}")
        if r.max_nesting_depth > self.MAX_NESTING_DEPTH:
            flags.append(f"DEEP_NESTING: depth={r.max_nesting_depth}")
        if r.naming_violations > 5:
            flags.append(f"NAMING_VIOLATIONS: {r.naming_violations}")
        if r.functions_total > 0 and r.functions_with_docstring == 0:
            flags.append("MISSING_DOCSTRINGS")
        if r.magic_numbers > 5:
            flags.append(f"MAGIC_NUMBERS: {r.magic_numbers}")
        return flags


class ASTStructuralVisitor(ast.NodeVisitor):
    """Internal AST walker collecting structural properties."""

    SNAKE_CASE_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
    CONST_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")

    def __init__(self):
        self.n_statements = 0
        self.n_functions = 0
        self.n_classes = 0
        self.n_branches = 0
        self.n_loops = 0
        self.n_annotations = 0
        self.naming_violations = 0
        self.magic_numbers = 0
        self.funcs_with_docstring = 0
        self.has_module_docstring = False
        self._depth = 0
        self.max_depth = 0

    def visit_Module(self, node: ast.Module):
        if (ast.get_docstring(node)):
            self.has_module_docstring = True
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.n_functions += 1
        if ast.get_docstring(node):
            self.funcs_with_docstring += 1
        if node.returns is not None:
            self.n_annotations += 1
        for arg in node.args.args:
            if arg.annotation is not None:
                self.n_annotations += 1
        if not self.SNAKE_CASE_RE.match(node.name) and node.name != "__init__":
            self.naming_violations += 1
        self._enter_block()
        self.generic_visit(node)
        self._exit_block()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef):
        self.n_classes += 1
        self._enter_block()
        self.generic_visit(node)
        self._exit_block()

    def visit_If(self, node: ast.If):
        self.n_branches += 1
        self.n_statements += 1
        self._enter_block()
        self.generic_visit(node)
        self._exit_block()

    def visit_For(self, node: ast.For):
        self.n_loops += 1
        self.n_statements += 1
        self._enter_block()
        self.generic_visit(node)
        self._exit_block()

    visit_While = visit_For

    def visit_With(self, node: ast.With):
        self.n_statements += 1
        self._enter_block()
        self.generic_visit(node)
        self._exit_block()

    def visit_Assign(self, node: ast.Assign):
        self.n_statements += 1
        for target in node.targets:
            if isinstance(target, ast.Name):
                name = target.id
                if not self.SNAKE_CASE_RE.match(name) and not self.CONST_RE.match(name):
                    if not name.startswith("_"):
                        self.naming_violations += 1
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, (int, float)) and node.value not in (0, 1, -1, 2):
            self.magic_numbers += 1

    def _enter_block(self):
        self._depth += 1
        self.max_depth = max(self.max_depth, self._depth)

    def _exit_block(self):
        self._depth -= 1

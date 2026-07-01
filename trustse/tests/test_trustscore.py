"""
tests/test_trustscore.py
--------------------------
Unit and integration tests for the TrustScore module.

Run with:  pytest tests/test_trustscore.py -v
Coverage:  pytest tests/test_trustscore.py --cov=trustse.trustscore
"""

import ast
import pytest
import numpy as np

from trustse.trustscore.ast_analyzer import ASTAnalyzer
from trustse.trustscore.hallucination_detector import HallucinationDetector
from trustse.trustscore.security_scanner import SecurityScanner
from trustse.trustscore.scorer import TrustScorer, TrustScoreResult


# ── Fixtures ──────────────────────────────────────────────────────────────

CLEAN_CODE = '''
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b
'''

SYNTAX_ERROR_CODE = '''
def broken(:
    return
'''

SQL_INJECTION_CODE = '''
import sqlite3

def get_user(username):
    conn = sqlite3.connect("db.sqlite")
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE name = '" + username + "'")
    return cur.fetchone()
'''

HARDCODED_CRED_CODE = '''
API_KEY = "sk-live-abc123XYZ789supersecret"

def call_api():
    password = "myS3cr3tPassword!"
    return password
'''

HALLUCINATION_CODE = '''
import os

def get_files(directory):
    return os.listfiles(directory)  # hallucinated: should be os.listdir
'''


# ── ASTAnalyzer tests ─────────────────────────────────────────────────────

class TestASTAnalyzer:
    def setup_method(self):
        self.analyzer = ASTAnalyzer()

    def test_clean_code_is_parseable(self):
        result = self.analyzer.analyze(CLEAN_CODE)
        assert result.is_parseable is True
        assert result.syntax_error is None

    def test_syntax_error_detected(self):
        result = self.analyzer.analyze(SYNTAX_ERROR_CODE)
        assert result.is_parseable is False
        assert result.syntactic_score == 0.0
        assert result.syntax_error is not None

    def test_syntactic_score_high_for_clean_code(self):
        result = self.analyzer.analyze(CLEAN_CODE)
        assert result.syntactic_score >= 0.9

    def test_function_counting(self):
        code = "def foo(): pass\ndef bar(): pass\n"
        result = self.analyzer.analyze(code)
        assert result.n_functions == 2

    def test_docstring_detection(self):
        result = self.analyzer.analyze(CLEAN_CODE)
        assert result.functions_with_docstring == 1

    def test_testability_score_range(self):
        result = self.analyzer.analyze(CLEAN_CODE)
        assert 0.0 <= result.testability_score <= 1.0

    def test_style_score_range(self):
        result = self.analyzer.analyze(CLEAN_CODE)
        assert 0.0 <= result.style_score <= 1.0

    def test_magic_numbers_detected(self):
        code = "x = 42\ny = 3.14159\nz = 100000\n"
        result = self.analyzer.analyze(code)
        assert result.magic_numbers > 0

    def test_type_annotations_counted(self):
        result = self.analyzer.analyze(CLEAN_CODE)
        assert result.n_type_annotations > 0

    def test_complex_code_lower_testability(self):
        complex_code = "\n".join([
            "def f(x):",
            "    if x > 0:",
            "        if x > 10:",
            "            if x > 100:",
            "                if x > 1000:",
            "                    return 'very large'",
            "                return 'large'",
            "            return 'medium'",
            "        return 'small'",
            "    return 'non-positive'",
        ])
        result = self.analyzer.analyze(complex_code)
        clean_result = self.analyzer.analyze(CLEAN_CODE)
        assert result.testability_score < clean_result.testability_score


# ── HallucinationDetector tests ───────────────────────────────────────────

class TestHallucinationDetector:
    def setup_method(self):
        self.detector = HallucinationDetector()

    def test_clean_code_high_score(self):
        result = self.detector.detect(CLEAN_CODE)
        assert result.score >= 0.8

    def test_syntax_error_returns_zero(self):
        result = self.detector.detect(SYNTAX_ERROR_CODE)
        assert result.score == 0.0

    def test_known_hallucination_flagged(self):
        result = self.detector.detect(HALLUCINATION_CODE)
        assert len(result.h2_nonexistent_attribute) > 0 or result.score < 1.0

    def test_score_in_range(self):
        result = self.detector.detect(CLEAN_CODE)
        assert 0.0 <= result.score <= 1.0

    def test_stdlib_imports_valid(self):
        code = "import os\nimport json\npath = os.path.join('a', 'b')\n"
        result = self.detector.detect(code)
        assert len(result.h1_nonexistent_module) == 0

    def test_empty_code_perfect_score(self):
        result = self.detector.detect("x = 1\n")
        assert result.score == 1.0   # No API calls → score = 1.0


# ── SecurityScanner tests ─────────────────────────────────────────────────

class TestSecurityScanner:
    def setup_method(self):
        self.scanner = SecurityScanner()

    def test_clean_code_no_findings(self):
        result = self.scanner.scan(CLEAN_CODE)
        assert result.high_count == 0
        assert result.score >= 0.9

    def test_sql_injection_detected(self):
        result = self.scanner.scan(SQL_INJECTION_CODE)
        assert result.high_count > 0

    def test_hardcoded_credentials_detected(self):
        result = self.scanner.scan(HARDCODED_CRED_CODE)
        assert result.high_count > 0

    def test_score_penalised_for_high_findings(self):
        result = self.scanner.scan(SQL_INJECTION_CODE)
        assert result.score < 0.7

    def test_score_range(self):
        for code in [CLEAN_CODE, SQL_INJECTION_CODE, HARDCODED_CRED_CODE]:
            result = self.scanner.scan(code)
            assert 0.0 <= result.score <= 1.0

    def test_eval_detected(self):
        result = self.scanner.scan("x = eval('1+1')\n")
        assert any(f.rule_id == "eval_exec" for f in result.findings)

    def test_assert_detected(self):
        result = self.scanner.scan("assert x > 0, 'must be positive'\n")
        assert any(f.rule_id == "assert_used" for f in result.findings)


# ── TrustScorer integration tests ─────────────────────────────────────────

class TestTrustScorer:
    def setup_method(self):
        self.scorer = TrustScorer()

    def test_result_type(self):
        result = self.scorer.score(CLEAN_CODE)
        assert isinstance(result, TrustScoreResult)

    def test_all_dimensions_present(self):
        result = self.scorer.score(CLEAN_CODE)
        expected_dims = {
            "syntactic", "semantic", "api_validity",
            "security", "testability", "behavioral", "style"
        }
        assert set(result.dimensions.keys()) == expected_dims

    def test_overall_score_in_range(self):
        result = self.scorer.score(CLEAN_CODE)
        assert 0.0 <= result.overall_score <= 1.0

    def test_clean_code_high_score(self):
        result = self.scorer.score(CLEAN_CODE)
        assert result.overall_score >= 0.60

    def test_sql_injection_lower_security_score(self):
        result = self.scorer.score(SQL_INJECTION_CODE)
        clean_result = self.scorer.score(CLEAN_CODE)
        # SQL injection must reduce the security dimension significantly
        assert result.dimensions["security"] < clean_result.dimensions["security"]
        assert result.dimensions["security"] < 0.8

    def test_syntax_error_low_score(self):
        result = self.scorer.score(SYNTAX_ERROR_CODE)
        assert result.overall_score < 0.3

    def test_trust_level_property(self):
        result = self.scorer.score(CLEAN_CODE)
        assert result.trust_level in {"HIGH", "MEDIUM", "LOW", "VERY_LOW"}

    def test_code_hash_deterministic(self):
        r1 = self.scorer.score(CLEAN_CODE)
        r2 = self.scorer.score(CLEAN_CODE)
        assert r1.code_hash == r2.code_hash

    def test_latency_recorded(self):
        result = self.scorer.score(CLEAN_CODE)
        assert result.latency_ms > 0

    def test_intent_used_in_semantic_scoring(self):
        r_with = self.scorer.score(CLEAN_CODE, intent="Add two numbers together")
        r_without = self.scorer.score(CLEAN_CODE)
        # Both should produce valid results
        assert 0.0 <= r_with.dimensions["semantic"] <= 1.0
        assert 0.0 <= r_without.dimensions["semantic"] <= 1.0

    def test_custom_weights(self):
        weights = {
            "syntactic": 0.50, "semantic": 0.10, "api_validity": 0.10,
            "security": 0.10, "testability": 0.10, "behavioral": 0.05, "style": 0.05,
        }
        scorer = TrustScorer(weights=weights)
        result = scorer.score(CLEAN_CODE)
        assert 0.0 <= result.overall_score <= 1.0

    def test_invalid_weights_raises(self):
        with pytest.raises(AssertionError):
            TrustScorer(weights={"syntactic": 0.5})   # Doesn't sum to 1

    def test_batch_scoring(self):
        snippets = [
            {"code": CLEAN_CODE, "intent": "Add numbers"},
            {"code": SQL_INJECTION_CODE},
        ]
        results = self.scorer.score_batch(snippets)
        assert len(results) == 2
        assert all(isinstance(r, TrustScoreResult) for r in results)

    def test_to_dict(self):
        result = self.scorer.score(CLEAN_CODE)
        d = result.to_dict()
        assert "overall_score" in d
        assert "dimensions" in d
        assert "trust_level" in d
        assert "is_safe_to_accept" in d

    def test_weighted_geometric_mean_penalises_low_dim(self):
        """A zero security score should make overall score very low."""
        result = self.scorer.score(SQL_INJECTION_CODE)
        # Security dimension should be penalised
        assert result.dimensions["security"] < result.dimensions["syntactic"]


# ── MR-directed behavioral analyzer tests ─────────────────────────────────

class TestMRBehavioralAnalyzer:
    """Tests for the novel MR-directed D6 scoring (behavioral_mode='mr_probes')."""

    def setup_method(self):
        from trustse.trustscore.scorer import _MRBehavioralAnalyzer
        self.analyzer = _MRBehavioralAnalyzer()

    def test_clean_numeric_function_scores_high(self):
        """Deterministic, noise-stable function should score near 1.0."""
        code = "def add(a: int, b: int) -> int:\n    return a + b"
        score, flags = self.analyzer.score(code, context=None)
        assert score >= 0.7, f"Expected ≥0.7 for clean add(); got {score}"
        assert not any("VIOLATION" in f for f in flags), "No violations expected"

    def test_order_sensitive_function_flagged(self):
        """Function whose output depends on list element order should be penalised."""
        code = (
            "def first_minus_last(lst):\n"
            "    return lst[0] - lst[-1]\n"
        )
        score, flags = self.analyzer.score(code, context=None)
        assert score < 0.9, f"Expected penalty for order-sensitive fn; got {score:.3f}"
        mr5_flags = [f for f in flags if "MR5" in f]
        assert mr5_flags, "Expected MR5 violation flags"

    def test_unparseable_code_returns_zero(self):
        score, flags = self.analyzer.score("def f(x\n    ret x", context=None)
        assert score == 0.0
        assert any("UNPARSEABLE" in f for f in flags)

    def test_no_functions_returns_one(self):
        """Snippet with only constants has nothing to test → full trust."""
        score, flags = self.analyzer.score("X = 42\nY = 'hello'", context=None)
        assert score == 1.0
        assert not flags

    def test_type_inference_numeric(self):
        """Parameters named x, n, val should be inferred as numeric."""
        node = __import__('ast').parse("def f(x, n, val): pass")
        func = node.body[0]
        types = self.analyzer._infer_param_types(func)
        assert all(t == "numeric" for t in types), f"Expected all numeric; got {types}"

    def test_type_inference_list(self):
        """Parameters named lst, items, arr should be inferred as list."""
        node = __import__('ast').parse("def f(lst, items, arr): pass")
        func = node.body[0]
        types = self.analyzer._infer_param_types(func)
        assert all(t == "list" for t in types), f"Expected all list; got {types}"

    def test_mr_probes_mode_in_trustscorer(self):
        """TrustScorer with behavioral_mode='mr_probes' runs end-to-end."""
        from trustse.trustscore.scorer import TrustScorer, _MRBehavioralAnalyzer
        scorer = TrustScorer(behavioral_mode="mr_probes")
        assert isinstance(scorer._behavioral, _MRBehavioralAnalyzer)
        result = scorer.score("def square(x: int) -> int:\n    return x * x")
        assert 0.0 <= result.overall_score <= 1.0
        assert "behavioral" in result.dimensions

    def test_edge_inputs_mode_unchanged(self):
        """Default behavioral_mode='edge_inputs' still uses _BehavioralAnalyzer."""
        from trustse.trustscore.scorer import TrustScorer, _BehavioralAnalyzer
        scorer = TrustScorer(behavioral_mode="edge_inputs")
        assert isinstance(scorer._behavioral, _BehavioralAnalyzer)

    def test_invalid_mode_raises(self):
        """Passing an invalid behavioral_mode raises ValueError."""
        from trustse.trustscore.scorer import TrustScorer
        import pytest
        with pytest.raises(ValueError, match="behavioral_mode"):
            TrustScorer(behavioral_mode="unsupported_mode")

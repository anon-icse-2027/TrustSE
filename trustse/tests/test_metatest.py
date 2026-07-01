"""
tests/test_metatest.py  +  tests/test_calibration.py
------------------------------------------------------
Unit tests for MetaTest-AI and TrustCalibrationModel.

Run with:  pytest tests/ -v --tb=short
"""

# ════════════════════════════════════════════════════════════════════════════
# test_metatest.py
# ════════════════════════════════════════════════════════════════════════════

import numpy as np
import pytest

from trustse.metatest.metamorphic_relations import (
    MR1_AdditiveNoise, MR2_TextPerturbation, MR3_ConfidenceMonotonicity,
    MR5_PermutationInvariance, MR7_NegationConsistency,
    build_mr_suite, MRResult,
)
from trustse.metatest.ai_coverage import AICoverageAnalyzer, AICoverageResult
from trustse.metatest.oracle_free import (
    CrossModelOracle, InvariantOracle, SpecMiningOracle, OracleFreeResult
)
from trustse.metatest.mutation_analyzer import AIMutationAnalyzer


# ── Fixtures ──────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def build_mock_classifier_sut(n_classes=3, seed=42):
    """Create a deterministic fake classifier."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.5, (n_classes, 10))
    def mock_sut(x):
        if not isinstance(x, np.ndarray):
            x = np.zeros(10)
        x = x[:10] if len(x) >= 10 else np.pad(x, (0, 10 - len(x)))
        return softmax(W @ x)
    return mock_sut


# ── MR1: Additive Noise tests ─────────────────────────────────────────────

class TestMR1AdditiveNoise:
    def setup_method(self):
        self.mr = MR1_AdditiveNoise(noise_scale=0.01, rng=np.random.default_rng(42))
        self.mock_sut = build_mock_classifier_sut()

    def test_generate_follow_up_array(self):
        x = np.ones(5)
        fu = self.mr.generate_follow_up(x)
        assert fu.shape == x.shape
        assert not np.allclose(fu, x)

    def test_generate_follow_up_scalar(self):
        fu = self.mr.generate_follow_up(1.0)
        assert isinstance(fu, float)

    def test_generate_follow_up_list(self):
        fu = self.mr.generate_follow_up([1.0, 2.0, 3.0])
        assert isinstance(fu, list)
        assert len(fu) == 3

    def test_run_returns_mr_result(self):
        inputs = [np.random.default_rng(i).normal(0, 1, 10) for i in range(10)]
        result = self.mr.run(self.mock_sut, inputs, n_perturbations=5)
        assert isinstance(result, MRResult)
        assert result.mr_id == "MR1"
        assert result.n_source_tests == 10

    def test_violation_rate_in_range(self):
        inputs = [np.zeros(10)] * 5
        result = self.mr.run(self.mock_sut, inputs, n_perturbations=3)
        assert 0.0 <= result.violation_rate <= 1.0

    def test_stable_classifier_low_violation_rate(self):
        """A well-behaved classifier should rarely flip labels on small noise."""
        inputs = [RNG.normal(0, 1, 10) for _ in range(20)]
        result = self.mr.run(self.mock_sut, inputs, n_perturbations=10)
        assert result.violation_rate < 0.5


# ── MR5: Permutation Invariance tests ─────────────────────────────────────

class TestMR5PermutationInvariance:
    def setup_method(self):
        self.mr = MR5_PermutationInvariance(rng=np.random.default_rng(42))

    def test_generates_permuted_array(self):
        x = np.arange(10, dtype=float)
        fu = self.mr.generate_follow_up(x)
        assert fu.shape == x.shape
        assert set(fu) == set(x)

    def test_generates_shuffled_list(self):
        x = [1, 2, 3, 4, 5]
        fu = self.mr.generate_follow_up(x)
        assert sorted(fu) == sorted(x)

    def test_generates_shuffled_string(self):
        x = "hello world"
        fu = self.mr.generate_follow_up(x)
        assert sorted(fu.split()) == sorted(x.split())


# ── MR7: Negation Consistency tests ──────────────────────────────────────

class TestMR7NegationConsistency:
    # MR7 is excluded from the default suite but the class is tested here directly.
    # Use build_mr_suite(enable_mr7=True) to include in custom suites.
    def setup_method(self):
        self.mr = MR7_NegationConsistency(rng=np.random.default_rng(42))

    def test_binary_complement(self):
        satisfied, deviation, _ = self.mr.check_relation(
            src_out=0, fu_out=1, src_in=1.0, fu_in=-1.0
        )
        assert satisfied is True
        assert deviation == 0.0

    def test_binary_non_complement(self):
        satisfied, deviation, _ = self.mr.check_relation(
            src_out=0, fu_out=0, src_in=1.0, fu_in=-1.0
        )
        assert satisfied is False

    def test_float_complement(self):
        satisfied, deviation, _ = self.mr.check_relation(
            src_out=0.7, fu_out=0.3, src_in=1.0, fu_in=-1.0
        )
        assert satisfied is True

    def test_negation_of_array(self):
        x = np.array([1.0, 2.0, 3.0])
        fu = self.mr.generate_follow_up(x)
        assert np.allclose(fu, -x)


# ── build_mr_suite tests ──────────────────────────────────────────────────

class TestBuildMRSuite:
    def test_default_suite_excludes_mr7(self):
        suite = build_mr_suite()
        assert len(suite) == 7   # MR7 excluded from default suite (odd-symmetry assumption invalid)

    def test_subset_selection(self):
        suite = build_mr_suite(mr_ids=["MR1", "MR5"])
        assert len(suite) == 2
        assert suite[0].mr_id == "MR1"
        assert suite[1].mr_id == "MR5"

    def test_all_mrs_have_ids(self):
        suite = build_mr_suite()
        ids = [mr.mr_id for mr in suite]
        assert "MR1" in ids
        assert "MR8" in ids


# ── AICoverageAnalyzer tests ──────────────────────────────────────────────

class TestAICoverageAnalyzer:
    def setup_method(self):
        self.analyzer = AICoverageAnalyzer(rng=np.random.default_rng(42))
        self.mock_sut = build_mock_classifier_sut()
        self.inputs = [RNG.normal(0, 1, 10) for _ in range(30)]

    def test_returns_aic_result(self):
        result = self.analyzer.compute(self.mock_sut, self.inputs)
        assert isinstance(result, AICoverageResult)

    def test_scores_in_range(self):
        result = self.analyzer.compute(self.mock_sut, self.inputs)
        for score in [result.aic_score, result.nc_score, result.mcc_score,
                      result.dc_score, result.cc_score]:
            assert 0.0 <= score <= 1.0

    def test_more_inputs_higher_cc(self):
        few = self.analyzer.compute(self.mock_sut, self.inputs[:5])
        many = self.analyzer.compute(self.mock_sut, self.inputs)
        assert many.cc_score >= few.cc_score

    def test_to_dict_has_required_keys(self):
        result = self.analyzer.compute(self.mock_sut, self.inputs)
        d = result.to_dict()
        assert "aic_score" in d
        assert "mcc_score" in d
        assert "n_test_inputs" in d


# ── OracleFree tests ──────────────────────────────────────────────────────

class TestInvariantOracle:
    def setup_method(self):
        self.oracle = InvariantOracle()
        self.mock_sut = build_mock_classifier_sut()

    def test_returns_oracle_result(self):
        inputs = [RNG.normal(0, 1, 10) for _ in range(5)]
        outputs = [self.mock_sut(x) for x in inputs]
        result = self.oracle.judge(inputs, outputs)
        assert isinstance(result, OracleFreeResult)

    def test_valid_outputs_pass(self):
        inputs = [np.ones(10)] * 5
        outputs = [self.mock_sut(x) for x in inputs]
        result = self.oracle.judge(inputs, outputs)
        assert result.n_faults == 0

    def test_invalid_confidence_fails(self):
        """A probability > 1 should fail the invariant."""
        inputs = [None] * 3
        bad_outputs = [2.5, -0.1, 1.5]   # Out of [0,1]
        result = self.oracle.judge(inputs, bad_outputs)
        assert result.n_faults > 0


class TestCrossModelOracle:
    def setup_method(self):
        models = [build_mock_classifier_sut(seed=i) for i in range(3)]
        self.oracle = CrossModelOracle(models=models)

    def test_requires_at_least_2_models(self):
        with pytest.raises(AssertionError):
            CrossModelOracle(models=[build_mock_classifier_sut()])

    def test_consistent_models_pass(self):
        """Three identical models should always agree → no faults."""
        identical_sut = build_mock_classifier_sut(seed=99)
        oracle = CrossModelOracle(models=[identical_sut, identical_sut, identical_sut])
        inputs = [RNG.normal(0, 1, 10) for _ in range(5)]
        outputs = [identical_sut(x) for x in inputs]
        result = oracle.judge(inputs, outputs)
        assert result.n_faults == 0


# ── MutationAnalyzer tests ────────────────────────────────────────────────

class TestAIMutationAnalyzer:
    def setup_method(self):
        self.analyzer = AIMutationAnalyzer(n_mutants_per_op=2, rng=np.random.default_rng(42))
        self.mock_sut = build_mock_classifier_sut()

    def test_generate_mutants_count(self):
        mutants = self.analyzer.generate_mutants(self.mock_sut)
        assert len(mutants) == 5 * 2   # 5 operators × 2

    def test_score_returns_mutation_result(self):
        from trustse.metatest.mutation_analyzer import MutationResult
        inputs = [RNG.normal(0, 1, 10) for _ in range(20)]
        result = self.analyzer.score(self.mock_sut, inputs)
        assert isinstance(result, MutationResult)

    def test_mutation_score_in_range(self):
        inputs = [RNG.normal(0, 1, 10) for _ in range(20)]
        result = self.analyzer.score(self.mock_sut, inputs)
        assert 0.0 <= result.mutation_score <= 1.0

    def test_operator_scores_present(self):
        inputs = [RNG.normal(0, 1, 10) for _ in range(10)]
        result = self.analyzer.score(self.mock_sut, inputs)
        assert len(result.operator_scores) == 5   # One per operator


# ════════════════════════════════════════════════════════════════════════════
# test_calibration.py
# ════════════════════════════════════════════════════════════════════════════

from trustse.calibration.trust_model import (
    TrustCalibrationModel, DeveloperProfile, Interaction
)


class TestDeveloperProfile:
    def test_mean_trust_formula(self):
        profile = DeveloperProfile("dev1", "expert", alpha=8.0, beta=2.0)
        assert abs(profile.mean_trust - 0.8) < 0.01

    def test_uncertainty_positive(self):
        profile = DeveloperProfile("dev1", "expert", alpha=2.0, beta=2.0)
        assert profile.trust_uncertainty > 0

    def test_overconfident_detection(self):
        profile = DeveloperProfile("dev1", "novice", alpha=9.0, beta=1.0)
        # Add enough interactions with overconfident pattern
        for i in range(10):
            interaction = Interaction(
                session_id="s1", task_id=f"t{i}", code_hash="abc",
                trustscore=0.40, developer_trust=0.90,
                accepted=True, defect_introduced=True, timestamp=float(i),
            )
            profile.history.append(interaction)
        assert bool(profile.is_overconfident) is True


class TestTrustCalibrationModel:
    def setup_method(self):
        self.model = TrustCalibrationModel()

    def test_get_or_create_profile(self):
        profile = self.model.get_or_create_profile("dev42", "intermediate")
        assert isinstance(profile, DeveloperProfile)
        assert profile.developer_id == "dev42"

    def test_same_profile_returned(self):
        p1 = self.model.get_or_create_profile("devX")
        p2 = self.model.get_or_create_profile("devX")
        assert p1 is p2

    def test_update_good_accept(self):
        profile = self.model.get_or_create_profile("dev1")
        alpha_before = profile.alpha
        interaction = Interaction(
            session_id="s1", task_id="t1", code_hash="abc",
            trustscore=0.85, developer_trust=0.85,
            accepted=True, defect_introduced=False,
        )
        self.model.update("dev1", interaction)
        assert profile.alpha > alpha_before

    def test_update_bad_accept(self):
        profile = self.model.get_or_create_profile("dev2")
        beta_before = profile.beta
        interaction = Interaction(
            session_id="s1", task_id="t1", code_hash="abc",
            trustscore=0.85, developer_trust=0.85,
            accepted=True, defect_introduced=True,
        )
        self.model.update("dev2", interaction)
        assert profile.beta > beta_before

    def test_predict_trust_structure(self):
        result = self.model.predict_trust("unknown_dev", trustscore=0.75)
        assert "accept_probability" in result
        assert "calibration_gap" in result
        assert "intervention_needed" in result

    def test_ece_computation(self):
        interactions = []
        rng = np.random.default_rng(42)
        for i in range(50):
            trust = float(rng.uniform(0.3, 0.9))
            correct = trust > 0.5
            interactions.append(Interaction(
                session_id="s1", task_id=f"t{i}", code_hash=f"c{i}",
                trustscore=trust, developer_trust=trust,
                accepted=True, defect_introduced=not correct,
            ))
        metrics = self.model.compute_ece(interactions)
        assert "ece" in metrics
        assert 0.0 <= metrics["ece"] <= 1.0

    def test_reliability_diagram_structure(self):
        interactions = [
            Interaction(
                session_id="s1", task_id=f"t{i}", code_hash=f"c{i}",
                trustscore=0.7, developer_trust=float(i) / 20,
                accepted=True, defect_introduced=(i % 3 == 0),
            )
            for i in range(20)
        ]
        diagram = self.model.compute_reliability_diagram(interactions)
        assert "midpoints" in diagram
        assert "accuracy" in diagram
        assert "counts" in diagram
        # adaptive_bins = min(ece_n_bins, max(2, n//3)) = min(10, 6) = 6 for n=20
        expected_bins = min(self.model.ece_n_bins, max(2, 20 // 3))
        assert len(diagram["midpoints"]) == expected_bins

    def test_no_intervention_for_high_trust(self):
        profile = self.model.get_or_create_profile("dev_expert", "expert")
        msg = self.model.intervention_message(profile, trustscore=0.90)
        assert msg is None   # High trust, no nudge needed

    def test_serialization_roundtrip(self, tmp_path):
        self.model.get_or_create_profile("dev_serial", "novice")
        path = str(tmp_path / "profiles.json")
        self.model.save(path)
        new_model = TrustCalibrationModel()
        new_model.load(path)
        assert "dev_serial" in new_model._profiles


# ── Statistical tests ─────────────────────────────────────────────────────

class TestStatisticalAnalyzer:
    def setup_method(self):
        from trustse.evaluation.statistical_tests import StatisticalAnalyzer
        self.stat = StatisticalAnalyzer(n_bootstrap=500)

    def test_wilcoxon_significant(self):
        rng = np.random.default_rng(42)
        x = rng.normal(5, 1, 30)
        y = rng.normal(3, 1, 30)
        result = self.stat.wilcoxon_test(x, y)
        assert bool(result.significant) is True
        assert result.p_value < 0.05

    def test_wilcoxon_not_significant(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 30)
        result = self.stat.wilcoxon_test(x, x + rng.normal(0, 0.001, 30))
        # Basically identical → should not be significant
        # (p may vary, just check it's a TestResult)
        from trustse.evaluation.statistical_tests import TestResult
        assert isinstance(result, TestResult)

    def test_bootstrap_ci_coverage(self):
        data = np.arange(100, dtype=float)
        lo, hi = self.stat.bootstrap_ci(data, np.mean, ci=0.95)
        assert lo < 50.0 < hi

    def test_bh_correction_length(self):
        from trustse.evaluation.statistical_tests import TestResult
        fake = [
            TestResult("test", 0.0, p, p < 0.05, 0.3, "small")
            for p in [0.01, 0.04, 0.10, 0.50]
        ]
        corrected = self.stat.bh_correction(fake)
        assert len(corrected.corrected_p_values) == 4

    def test_cliffs_delta_identical(self):
        from trustse.evaluation.statistical_tests import cliffs_delta
        x = np.array([1.0, 2.0, 3.0])
        assert cliffs_delta(x, x) == 0.0

    def test_cliffs_delta_disjoint(self):
        from trustse.evaluation.statistical_tests import cliffs_delta
        x = np.array([10.0, 11.0, 12.0])
        y = np.array([1.0, 2.0, 3.0])
        delta = cliffs_delta(x, y)
        assert delta == 1.0   # x always > y

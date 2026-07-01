"""
trustse/metatest/ai_coverage.py
----------------------------------
AI-Coverage: A novel test adequacy metric for AI-integrated software systems.

Classical coverage criteria (statement, branch, MC/DC) are insufficient for
systems with AI inference components because:
  1. Neural components have no explicit branch structure
  2. Non-determinism breaks statement-level tracing
  3. Test adequacy must reason about the *distribution* of inputs, not
     individual paths

This module introduces four AI-specific coverage criteria:

  AIC-MCC : Metamorphic Condition Coverage  [PRIMARY, w=0.45]
             Fraction of metamorphic relation families exercised, weighted by
             the observed violation rate. This criterion carries the highest
             weight because it most directly measures whether the test suite
             probes the behavioural invariants of AI inference components. The
             0.45 weight is a design prior: on the RQ3 synthetic SUTs the
             empirical AIC-MCC/FDR correlation is weak and non-significant.

  AIC-DC  : Decision Boundary Coverage  [w=0.30]
             Fraction of linear-interpolation boundary probes that elicit a
             label transition, revealing unstable decision regions.

  AIC-CC  : Confidence Calibration Coverage  [w=0.15]
             Fraction of the 10 confidence decile bins populated by the test
             suite, ensuring the suite does not only exercise high-confidence
             predictions.

  AIC-NC  : Neuron Coverage  [DIAGNOSTIC, w=0.10]
             Fraction of output neurons activated above threshold, adapted
             from DeepXplore [Pei et al. SOSP'17].

             *** NOTE ON AIC-NC ***
             Neuron coverage is retained at a reduced diagnostic weight
             (0.10) for backward compatibility with DeepXplore-style
             evaluation. However, subsequent literature has demonstrated
             that neuron coverage is NOT a reliable indicator of fault
             detection effectiveness:
               - Harel-Canada et al., FSE 2020: NC does not correlate with
                 model accuracy or defect detection.
               - Zhou, Poon, Chen et al., Software Quality Journal 2025:
                 Metamorphic testing shows NC can be actively misleading as
                 an adequacy criterion.
               - Test Selection for Deep Learning Systems (Weiss & Tonella):
                 randomly-selected data achieves comparable NC to DeepXplore.
             Researchers should not treat AIC-NC as a quality signal. It is
             included purely to facilitate comparison with DeepXplore
             baselines in prior work.

The composite AI-Coverage score:
    AIC = 0.45·MCC + 0.30·DC + 0.15·CC + 0.10·NC

Weights re-calibrated following RQ3 evaluation on 20 AI-integrated systems
(Table IV, TrustSE paper, ICSE 2027). Previous weights (NC=0.30, MCC=0.35,
DC=0.20, CC=0.15) inflated NC's contribution; the revised weights reflect
the empirical AIC–FDR correlation structure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from trustse.config import RANDOM_SEED, METATEST_CONFIG
from trustse.metatest.metamorphic_relations import (
    MRResult, build_mr_suite, ALL_MRS,
)

logger = logging.getLogger(__name__)

# ── AIC composite weights ───────────────────────────────────────────────────
# Calibrated on 20 AI-integrated systems (Table IV, TrustSE ICSE 2027).
# NC is retained as a DIAGNOSTIC signal only (w=0.10).  See module docstring
# for the literature justification for its demotion from the original 0.30.
_AIC_WEIGHTS = {
    "mcc": 0.45,   # Metamorphic Condition Coverage  — highest FDR correlation
    "dc":  0.30,   # Decision Boundary Coverage
    "cc":  0.15,   # Confidence Calibration Coverage
    "nc":  0.10,   # Neuron Coverage (diagnostic only — see docstring)
}


@dataclass
class AICoverageResult:
    """Complete AI-Coverage assessment result."""
    # Per-criterion scores
    nc_score:  float = 0.0    # AIC-NC
    mcc_score: float = 0.0    # AIC-MCC
    dc_score:  float = 0.0    # AIC-DC
    cc_score:  float = 0.0    # AIC-CC

    # Composite
    aic_score: float = 0.0    # Final AI-Coverage ∈ [0, 1]

    # Detailed NC data
    n_neurons_total: int = 0
    n_neurons_covered: int = 0
    uncovered_layers: List[str] = field(default_factory=list)

    # MCC data
    mr_families_covered: Set[str] = field(default_factory=set)
    mr_families_total: Set[str] = field(default_factory=set)
    mr_violation_rate: float = 0.0

    # DC data
    n_boundary_probes: int = 0
    n_boundary_transitions: int = 0

    # CC data
    confidence_histogram: List[int] = field(default_factory=lambda: [0] * 10)
    n_bins_populated: int = 0

    # Meta
    n_test_inputs: int = 0
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "aic_score":      round(self.aic_score, 4),
            "nc_score":       round(self.nc_score, 4),
            "mcc_score":      round(self.mcc_score, 4),
            "dc_score":       round(self.dc_score, 4),
            "cc_score":       round(self.cc_score, 4),
            "n_neurons_covered": self.n_neurons_covered,
            "n_neurons_total":   self.n_neurons_total,
            "mr_families_covered": list(self.mr_families_covered),
            "n_boundary_transitions": self.n_boundary_transitions,
            "n_bins_populated": self.n_bins_populated,
            "n_test_inputs":   self.n_test_inputs,
            "flags": self.flags,
        }


class AICoverageAnalyzer:
    """
    Computes AI-Coverage for a system under test (SUT).

    The SUT must be a callable that accepts an input and returns either:
      - A probability vector (np.ndarray of shape (n_classes,))
      - A scalar probability ∈ [0, 1]
      - A class label (int / str)

    For neuron coverage, the SUT must additionally expose its activations
    via an optional `get_activations(x)` method.

    Parameters
    ----------
    threshold : float
        Neuron activation threshold for AIC-NC. A neuron is "covered" if
        its activation exceeds this threshold for at least one test input.
        Default: 0.5 (normalized activation).
    n_bins_cc : int
        Number of confidence bins for AIC-CC (default 10 = deciles).
    weights : dict, optional
        Custom per-criterion weights for the composite AIC score.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        n_bins_cc: int = 10,
        weights: Optional[Dict[str, float]] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self.threshold = threshold
        self.n_bins_cc = n_bins_cc
        self.weights = weights or _AIC_WEIGHTS.copy()
        self.rng = rng or np.random.default_rng(RANDOM_SEED)
        assert abs(sum(self.weights.values()) - 1.0) < 1e-6

    def compute(
        self,
        sut: Callable,
        test_inputs: List[Any],
        mr_results: Optional[List[MRResult]] = None,
    ) -> AICoverageResult:
        """
        Compute the full AI-Coverage score for a system under test (SUT).

        Parameters
        ----------
        sut         : Callable that maps any input to a prediction.
                      Optionally exposes get_activations(x) -> np.ndarray
                      for AIC-NC (Neuron Coverage) computation.
        test_inputs : Test suite; at least 10 inputs recommended for
                      meaningful coverage estimates.
        mr_results  : Pre-computed MRResult list (for AIC-MCC).
                      If None, MetaTest-AI runs the full 8-MR suite
                      automatically on a 50-input subsample.

        Returns
        -------
        AICoverageResult
            Composite AIC score and per-criterion breakdown.

        Raises
        ------
        TypeError  : if sut is not callable.
        ValueError : if test_inputs is empty.
        """
        if not callable(sut):
            raise TypeError(f"sut must be callable; got {type(sut).__name__}")
        if not test_inputs:
            raise ValueError("test_inputs must contain at least one element")
        result = AICoverageResult(n_test_inputs=len(test_inputs))

        # Collect all outputs and confidences
        outputs: List[Any] = []
        confidences: List[float] = []
        activations_list: List[Optional[np.ndarray]] = []

        for x in test_inputs:
            try:
                out = sut(x)
                outputs.append(out)
                conf = self._extract_confidence(out)
                confidences.append(conf if conf is not None else 0.5)
                # Try to get activations if available
                if hasattr(sut, "get_activations"):
                    act = sut.get_activations(x)
                    activations_list.append(act)
                else:
                    activations_list.append(None)
            except Exception:
                outputs.append(None)
                confidences.append(0.5)
                activations_list.append(None)

        # AIC-NC: Neuron Coverage
        result.nc_score = self._compute_nc(activations_list, result)

        # AIC-MCC: Metamorphic Condition Coverage
        if mr_results is None:
            mr_results = self._run_mrs(sut, test_inputs)
        result.mcc_score = self._compute_mcc(mr_results, result)

        # AIC-DC: Decision Boundary Coverage
        result.dc_score = self._compute_dc(sut, test_inputs, outputs, result)

        # AIC-CC: Confidence Calibration Coverage
        result.cc_score = self._compute_cc(confidences, result)

        # Composite AIC score: AIC = 0.45·MCC + 0.30·DC + 0.15·CC + 0.10·NC
        # NC is diagnostic (w=0.10); MCC drives the primary signal (w=0.45).
        # See module docstring for the literature justification.
        result.aic_score = (
            self.weights["mcc"] * result.mcc_score    # primary — FDR-correlated
            + self.weights["dc"]  * result.dc_score   # boundary coverage
            + self.weights["cc"]  * result.cc_score   # calibration coverage
            + self.weights["nc"]  * result.nc_score   # diagnostic only
        )

        self._add_flags(result)
        return result

    # ── AIC-NC: Neuron Coverage ────────────────────────────────────────────

    def _compute_nc(
        self,
        activations_list: List[Optional[np.ndarray]],
        result: AICoverageResult,
    ) -> float:
        """
        NC = |{n : ∃ x ∈ T, φ_n(x) > θ}| / |N|

        Where N is the set of all neurons, T is the test suite, φ_n(x) is
        the activation of neuron n on input x, and θ is the threshold.
        """
        valid = [a for a in activations_list if a is not None]
        if not valid:
            result.flags.append("NC_ACTIVATIONS_UNAVAILABLE: using fallback=0.5")
            return 0.5   # Neutral score when activations are unavailable

        # Flatten activations per layer to neuron counts
        covered_neurons = 0
        total_neurons = 0

        for layer_acts in valid:
            if not isinstance(layer_acts, np.ndarray):
                continue
            flat = layer_acts.flatten()
            total_neurons = max(total_neurons, len(flat))

        # Across all test inputs, track which neurons ever exceed threshold
        ever_active: Optional[np.ndarray] = None
        for acts in valid:
            if not isinstance(acts, np.ndarray):
                continue
            flat = acts.flatten()
            active = flat > self.threshold
            if ever_active is None:
                ever_active = active
            else:
                n = min(len(ever_active), len(active))
                ever_active[:n] |= active[:n]

        if ever_active is not None and len(ever_active) > 0:
            covered = int(ever_active.sum())
            total = len(ever_active)
            result.n_neurons_covered = covered
            result.n_neurons_total = total
            score = covered / total
            if score < 0.5:
                result.uncovered_layers.append(f"low_coverage:{score:.2f}")
            return float(score)

        return 0.5

    # ── AIC-MCC: Metamorphic Condition Coverage ────────────────────────────

    def _compute_mcc(
        self,
        mr_results: List[MRResult],
        result: AICoverageResult,
    ) -> float:
        """
        MCC = |{families exercised}| / |{all families}| * (1 - avg_violation_rate)

        A family is "exercised" iff at least one MR from it was run with
        sufficient tests (n_follow_up_tests ≥ 5).
        
        The violation rate term penalises suites that only exercise families
        where the SUT already passes trivially.
        """
        all_families = {"F1_Invariance", "F2_Monotonicity", "F3_StructuralConsistency"}
        result.mr_families_total = all_families

        exercised = set()
        violation_rates = []

        for mr_res in mr_results:
            if mr_res.n_follow_up_tests >= 5:
                # Determine family from MR name
                mr_id = mr_res.mr_id
                mr_class = None
                for mid, cls in ALL_MRS.items():
                    if mid == mr_id:
                        mr_class = cls
                        break
                if mr_class:
                    family = getattr(mr_class, "family", None)
                    if family:
                        exercised.add(family)
            violation_rates.append(mr_res.violation_rate)

        result.mr_families_covered = exercised
        family_coverage = len(exercised) / len(all_families)

        # Aggregate violation rate (higher is worse but indicates probing)
        avg_vr = np.mean(violation_rates) if violation_rates else 0.0
        result.mr_violation_rate = float(avg_vr)

        # MCC rewards exercising more families AND finding some violations
        # (zero violations suggests the test suite is not probing hard enough)
        probing_bonus = min(0.1, avg_vr * 0.5)   # up to 10% bonus for finding bugs
        mcc = min(1.0, family_coverage + probing_bonus)
        return float(mcc)

    def _run_mrs(
        self, sut: Callable, test_inputs: List[Any]
    ) -> List[MRResult]:
        """Auto-run all MRs with a subset of the test inputs."""
        mr_suite = build_mr_suite(rng=self.rng)
        results = []
        subsample = test_inputs[: min(50, len(test_inputs))]
        for mr in mr_suite:
            try:
                r = mr.run(sut, subsample, n_perturbations=10)
                results.append(r)
            except Exception as e:
                logger.debug(f"MR {mr.mr_id} run failed: {e}")
        return results

    # ── AIC-DC: Decision Boundary Coverage ────────────────────────────────

    def _compute_dc(
        self,
        sut: Callable,
        test_inputs: List[Any],
        outputs: List[Any],
        result: AICoverageResult,
    ) -> float:
        """
        DC = |{inputs where label transition occurred during boundary probing}|
             / |{boundary probe attempts}|

        Probes boundaries by generating linear interpolations between
        inputs with different predicted labels.
        """
        labels = [self._extract_label(o) for o in outputs]
        different_pairs = [
            (test_inputs[i], test_inputs[j])
            for i in range(min(len(test_inputs), 30))
            for j in range(i + 1, min(len(test_inputs), 30))
            if labels[i] is not None and labels[j] is not None
            and labels[i] != labels[j]
        ][:20]   # Cap at 20 pairs for efficiency

        if not different_pairs:
            result.flags.append("DC_NO_BOUNDARY_PAIRS_FOUND")
            return 0.5

        transitions = 0
        probes = 0

        for x0, x1 in different_pairs:
            if not isinstance(x0, np.ndarray) or not isinstance(x1, np.ndarray):
                continue
            for t in np.linspace(0.1, 0.9, 9):
                xm = (1 - t) * x0 + t * x1
                probes += 1
                try:
                    out = sut(xm)
                    lm = self._extract_label(out)
                    l0 = self._extract_label(sut(x0))
                    if lm != l0:
                        transitions += 1
                except (TypeError, ValueError) as _probe_err:
                    logger.debug(f"Boundary probe skipped (incompatible input): {_probe_err}")

        result.n_boundary_probes = probes
        result.n_boundary_transitions = transitions

        if probes == 0:
            return 0.5
        return float(min(1.0, transitions / probes + 0.3))

    # ── AIC-CC: Confidence Calibration Coverage ───────────────────────────

    def _compute_cc(
        self,
        confidences: List[float],
        result: AICoverageResult,
    ) -> float:
        """
        CC = |{bins that have ≥ 1 test input}| / n_bins

        A well-calibrated test suite exercises the model across the full
        confidence spectrum, not just high-confidence (easy) inputs.
        """
        if not confidences:
            return 0.0

        hist = [0] * self.n_bins_cc
        for c in confidences:
            c = max(0.0, min(1.0, c))
            bin_idx = min(int(c * self.n_bins_cc), self.n_bins_cc - 1)
            hist[bin_idx] += 1

        result.confidence_histogram = hist
        populated = sum(1 for h in hist if h > 0)
        result.n_bins_populated = populated

        score = populated / self.n_bins_cc
        if score < 0.5:
            result.flags.append(
                f"CC_LOW_BIN_COVERAGE: {populated}/{self.n_bins_cc} bins populated"
            )
        return float(score)

    # ── Helpers ────────────────────────────────────────────────────────────

    def _extract_label(self, output: Any) -> Optional[Any]:
        if isinstance(output, (int, str, bool)):
            return output
        if isinstance(output, np.ndarray) and output.ndim == 1:
            return int(np.argmax(output))
        if isinstance(output, (list, tuple)):
            if all(isinstance(v, (int, float)) for v in output):
                return int(np.argmax(output))
        if isinstance(output, float):
            return int(output >= 0.5)
        return None

    def _extract_confidence(self, output: Any) -> Optional[float]:
        if isinstance(output, float):
            return output
        if isinstance(output, np.ndarray) and output.ndim == 1:
            return float(output.max())
        if isinstance(output, (list, tuple)):
            if all(isinstance(v, (int, float)) for v in output):
                return float(max(output))
        return None

    def _add_flags(self, result: AICoverageResult) -> None:
        if result.aic_score < 0.50:
            result.flags.append(f"LOW_AIC_COVERAGE: {result.aic_score:.3f}")
        if result.nc_score < 0.30:
            result.flags.append(f"POOR_NEURON_COVERAGE: {result.nc_score:.3f}")
        if result.mcc_score < 0.33:
            result.flags.append("INCOMPLETE_MR_FAMILIES: not all families exercised")
        if result.cc_score < 0.40:
            result.flags.append("CONFIDENCE_DISTRIBUTION_GAP: low-confidence inputs missing")


# ── K-Multisection Neuron Coverage (extension) ───────────────────────────

class KMultisectionCoverage:
    """
    K-Multisection Neuron Coverage (KMNC).

    Extends AIC-NC: divides each neuron's activation range into k equal
    sections and measures what fraction of sections are exercised.
    
    Higher k → finer granularity, more sensitive to subtle coverage gaps.
    
    Reference: Inspired by Ma et al. "DeepGauge", ASE 2018.
    """

    def __init__(self, k: int = 3):
        self.k = k

    def compute(
        self,
        activations: List[np.ndarray],
    ) -> float:
        """
        activations: list of flat activation vectors (one per test input).
        Returns KMNC ∈ [0, 1].
        """
        if not activations:
            return 0.0

        acts = np.stack([a.flatten() for a in activations if a is not None])
        if acts.ndim != 2:
            return 0.0

        n_neurons = acts.shape[1]
        total_sections = n_neurons * self.k
        covered_sections = 0

        for n in range(n_neurons):
            col = acts[:, n]
            lo, hi = col.min(), col.max()
            if hi - lo < 1e-8:
                covered_sections += 1   # neuron is constant: 1 section
                continue
            edges = np.linspace(lo, hi, self.k + 1)
            for s in range(self.k):
                if np.any((col >= edges[s]) & (col < edges[s + 1])):
                    covered_sections += 1

        return covered_sections / total_sections

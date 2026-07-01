"""
trustse/metatest/oracle_free.py
----------------------------------
Oracle-Free Testing Framework for AI-Integrated Systems.

The "oracle problem" — not knowing the expected output for a given input —
is the central challenge of testing AI components. This module implements
three oracle-free strategies that sidestep the need for a ground-truth oracle:

  1. Cross-model consensus oracle
     When multiple AI models agree, their consensus serves as a proxy oracle.
     Disagreement itself is a fault signal.

  2. Invariant-based oracle (metamorphic)
     Structural properties that must hold regardless of the correct output
     (see metamorphic_relations.py). Violations flag oracle-free faults.

  3. Pseudo-oracle via spec mining
     Automatically mines input–output contracts from passing executions
     and uses learned contracts to judge new executions.

Reference: Section 4.3.2, TrustSE paper (oracle-free strategy catalogue).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import LabelEncoder

from trustse.config import RANDOM_SEED

logger = logging.getLogger(__name__)


@dataclass
class OracleFinding:
    oracle_type: str
    input_value: Any
    output_value: Any
    verdict: str          # PASS | FAIL | UNCERTAIN
    confidence: float     # [0, 1]
    explanation: str


@dataclass
class OracleFreeResult:
    oracle_name: str
    n_tests: int = 0
    n_faults: int = 0
    n_uncertain: int = 0
    findings: List[OracleFinding] = field(default_factory=list)
    fault_rate: float = 0.0

    def finalise(self):
        if self.n_tests > 0:
            self.fault_rate = self.n_faults / self.n_tests


# ── Base oracle ────────────────────────────────────────────────────────────

class OracleFreeOracle(ABC):
    """Abstract oracle that judges test outcomes without ground truth."""

    name: str

    @abstractmethod
    def judge(
        self, inputs: List[Any], outputs: List[Any]
    ) -> OracleFreeResult:
        """Evaluate a batch of (input, output) pairs."""


# ── 1. Cross-model consensus oracle ───────────────────────────────────────

class CrossModelOracle(OracleFreeOracle):
    """
    Treats disagreement among N independently-trained models as a fault signal.

    Given models m₁, …, mₙ and input x, the oracle raises a flag when
    more than (1 - consensus_threshold) of models disagree with the majority.

    Best used when:
      - Multiple model variants are available (different seeds / architectures)
      - The task is classification (discrete labels)
      - Models are trained on the same data distribution
    """

    name = "cross_model_consensus"

    def __init__(
        self,
        models: List[Callable],
        consensus_threshold: float = 0.75,
    ):
        assert len(models) >= 2, "Cross-model oracle requires ≥ 2 models"
        self.models = models
        self.consensus_threshold = consensus_threshold

    def judge(self, inputs: List[Any], outputs: List[Any]) -> OracleFreeResult:
        result = OracleFreeResult(oracle_name=self.name, n_tests=len(inputs))

        for x, primary_out in zip(inputs, outputs):
            # Collect all model outputs for this input
            all_outputs = [primary_out]
            for m in self.models[1:]:
                try:
                    all_outputs.append(m(x))
                except Exception as _model_err:
                    logger.debug(f"Model {getattr(m, '__name__', repr(m))} failed on input: {_model_err}")

            labels = [self._to_label(o) for o in all_outputs if o is not None]
            if len(labels) < 2:
                result.n_uncertain += 1
                result.findings.append(OracleFinding(
                    oracle_type=self.name, input_value=x, output_value=primary_out,
                    verdict="UNCERTAIN", confidence=0.0,
                    explanation="Not enough model outputs to judge consensus",
                ))
                continue

            from collections import Counter
            counts = Counter(labels)
            majority_label, majority_count = counts.most_common(1)[0]
            consensus = majority_count / len(labels)

            if consensus >= self.consensus_threshold:
                primary_label = self._to_label(primary_out)
                if primary_label == majority_label:
                    verdict, conf = "PASS", consensus
                    expl = f"Primary agrees with {consensus:.0%} consensus: {majority_label}"
                else:
                    verdict, conf = "FAIL", consensus
                    expl = f"Primary={primary_label} disagrees with consensus={majority_label}"
                    result.n_faults += 1
            else:
                verdict, conf = "UNCERTAIN", 1 - consensus
                expl = f"No consensus (max={consensus:.0%})"
                result.n_uncertain += 1

            result.findings.append(OracleFinding(
                oracle_type=self.name, input_value=x, output_value=primary_out,
                verdict=verdict, confidence=float(conf), explanation=expl,
            ))

        result.finalise()
        return result

    def _to_label(self, output: Any) -> Any:
        if isinstance(output, np.ndarray) and output.ndim == 1:
            return int(np.argmax(output))
        if isinstance(output, (list, tuple)):
            return int(np.argmax(output))
        return output


# ── 2. Invariant-based oracle ─────────────────────────────────────────────

class InvariantOracle(OracleFreeOracle):
    """
    Checks that learned or specified input–output invariants hold.

    Invariants are predicates I(x, y) → {True, False} that must be True
    for every (input, output) pair produced by a correct AI system.

    Examples:
      - Confidence ∈ [0, 1] for probability-outputting models
      - Output length ≤ input length × k (for summarisation models)
      - Positive input → positive output (monotonicity)
      - Output class unchanged when input confidence exceeds 0.95
    """

    name = "invariant_oracle"

    def __init__(self, invariants: Optional[List[Callable]] = None):
        self.invariants = invariants or self._default_invariants()

    def judge(self, inputs: List[Any], outputs: List[Any]) -> OracleFreeResult:
        result = OracleFreeResult(oracle_name=self.name, n_tests=len(inputs))

        for x, y in zip(inputs, outputs):
            violations = []
            for inv in self.invariants:
                try:
                    ok = inv(x, y)
                    if not ok:
                        violations.append(inv.__name__)
                except (TypeError, AttributeError) as _inv_err:
                    logger.debug(f"Invariant {inv.__name__} raised {type(_inv_err).__name__}: {_inv_err}")

            if violations:
                result.n_faults += 1
                result.findings.append(OracleFinding(
                    oracle_type=self.name, input_value=x, output_value=y,
                    verdict="FAIL", confidence=1.0,
                    explanation=f"Invariant violations: {violations}",
                ))
            else:
                result.findings.append(OracleFinding(
                    oracle_type=self.name, input_value=x, output_value=y,
                    verdict="PASS", confidence=0.9, explanation="All invariants hold",
                ))

        result.finalise()
        return result

    def _default_invariants(self) -> List[Callable]:
        def confidence_range(x: Any, y: Any) -> bool:
            """Output probability must be in [0, 1]."""
            if isinstance(y, float):
                return 0.0 <= y <= 1.0
            if isinstance(y, np.ndarray) and y.ndim == 1:
                return bool(np.all(y >= 0) and np.all(y <= 1))
            return True
        confidence_range.__name__ = "confidence_range"

        def probabilities_sum_to_one(x: Any, y: Any) -> bool:
            """For probability vectors, sum should be ≈ 1."""
            if isinstance(y, np.ndarray) and y.ndim == 1 and len(y) > 1:
                return abs(y.sum() - 1.0) < 0.01
            return True
        probabilities_sum_to_one.__name__ = "probabilities_sum_to_one"

        def not_all_zeros(x: Any, y: Any) -> bool:
            """Output should not be trivially zero."""
            if isinstance(y, np.ndarray):
                return not np.all(y == 0)
            return True
        not_all_zeros.__name__ = "not_all_zeros"

        return [confidence_range, probabilities_sum_to_one, not_all_zeros]


# ── 3. Spec-mining oracle (contract learning) ─────────────────────────────

class SpecMiningOracle(OracleFreeOracle):
    """
    Automatically mines input–output contracts from "trusted" executions
    (inputs where the model has demonstrated historically high confidence),
    then uses learned contracts to judge new (lower-confidence) outputs.

    Mining strategy:
      - For numeric outputs: learn range [min, max] from trusted executions
      - For class outputs: learn expected class distribution
      - For confidence: learn calibration curve from trusted inputs
    """

    name = "spec_mining"

    def __init__(
        self,
        confidence_threshold_for_mining: float = 0.90,
        rng: Optional[np.random.Generator] = None,
    ):
        self.confidence_threshold = confidence_threshold_for_mining
        self.rng = rng or np.random.default_rng(RANDOM_SEED)
        self._mined_ranges: Dict[str, Tuple[float, float]] = {}
        self._mined_class_dist: Optional[np.ndarray] = None
        self._is_fitted = False

    def mine(
        self,
        sut: Callable,
        trusted_inputs: List[Any],
    ) -> "SpecMiningOracle":
        """
        Run the SUT on trusted inputs to mine contracts.
        Only uses outputs where the model confidence exceeds the threshold.
        """
        high_conf_outputs = []
        for x in trusted_inputs:
            try:
                y = sut(x)
                conf = self._extract_confidence(y)
                if conf is not None and conf >= self.confidence_threshold:
                    high_conf_outputs.append(y)
            except Exception as _sut_err:
                logger.debug(f"SUT failed during spec mining: {type(_sut_err).__name__}: {_sut_err}")

        if not high_conf_outputs:
            logger.warning("No high-confidence outputs found for spec mining")
            return self

        # Mine numeric range contracts
        numeric_outputs = [
            y for y in high_conf_outputs
            if isinstance(y, (int, float, np.floating))
        ]
        if numeric_outputs:
            vals = np.array(numeric_outputs, dtype=float)
            self._mined_ranges["output_value"] = (
                float(vals.min()), float(vals.max())
            )

        # Mine class distribution
        labels = [self._to_label(y) for y in high_conf_outputs]
        int_labels = [l for l in labels if isinstance(l, int)]
        if int_labels:
            n_classes = max(int_labels) + 1
            counts = np.bincount(int_labels, minlength=n_classes).astype(float)
            self._mined_class_dist = counts / counts.sum()

        self._is_fitted = True
        logger.info(
            f"Spec mining complete: {len(high_conf_outputs)} trusted outputs used"
        )
        return self

    def judge(self, inputs: List[Any], outputs: List[Any]) -> OracleFreeResult:
        if not self._is_fitted:
            raise RuntimeError("Call mine() before judge()")

        result = OracleFreeResult(oracle_name=self.name, n_tests=len(inputs))

        for x, y in zip(inputs, outputs):
            violations = []
            confidence = 0.8

            # Check numeric range
            if "output_value" in self._mined_ranges and isinstance(y, (int, float)):
                lo, hi = self._mined_ranges["output_value"]
                margin = 0.2 * (hi - lo)
                if not (lo - margin <= y <= hi + margin):
                    violations.append(
                        f"output {y:.3f} outside mined range [{lo:.3f}, {hi:.3f}]"
                    )

            # Check class distribution plausibility
            if self._mined_class_dist is not None:
                label = self._to_label(y)
                if isinstance(label, int) and label < len(self._mined_class_dist):
                    prior_prob = self._mined_class_dist[label]
                    if prior_prob < 0.02:   # Predicting a very rare class
                        violations.append(
                            f"class {label} has prior probability {prior_prob:.3f}"
                        )

            verdict = "FAIL" if violations else "PASS"
            if violations:
                result.n_faults += 1

            result.findings.append(OracleFinding(
                oracle_type=self.name, input_value=x, output_value=y,
                verdict=verdict, confidence=confidence,
                explanation="; ".join(violations) if violations else "within mined spec",
            ))

        result.finalise()
        return result

    def _extract_confidence(self, output: Any) -> Optional[float]:
        if isinstance(output, float) and 0 <= output <= 1:
            return output
        if isinstance(output, np.ndarray) and output.ndim == 1:
            return float(output.max())
        return None

    def _to_label(self, output: Any) -> Optional[Any]:
        if isinstance(output, np.ndarray) and output.ndim == 1:
            return int(np.argmax(output))
        if isinstance(output, (int, str, bool)):
            return output
        return None


# ── Composite oracle ──────────────────────────────────────────────────────

class CompositeOracle(OracleFreeOracle):
    """
    Combines multiple oracle-free strategies by majority vote.
    A fault is flagged when the majority of oracles report FAIL.
    """

    name = "composite"

    def __init__(self, oracles: List[OracleFreeOracle]):
        assert len(oracles) >= 2
        self.oracles = oracles

    def judge(self, inputs: List[Any], outputs: List[Any]) -> OracleFreeResult:
        all_results = [o.judge(inputs, outputs) for o in self.oracles]
        result = OracleFreeResult(oracle_name=self.name, n_tests=len(inputs))

        for i in range(len(inputs)):
            verdicts = []
            for or_res in all_results:
                if i < len(or_res.findings):
                    verdicts.append(or_res.findings[i].verdict)

            n_fail = verdicts.count("FAIL")
            n_pass = verdicts.count("PASS")
            n_unc  = verdicts.count("UNCERTAIN")

            if n_fail > n_pass:
                result.n_faults += 1
                final = "FAIL"
                expl = f"Majority FAIL ({n_fail}/{len(verdicts)} oracles)"
            elif n_pass > n_fail:
                final = "PASS"
                expl = f"Majority PASS ({n_pass}/{len(verdicts)} oracles)"
            else:
                result.n_uncertain += 1
                final = "UNCERTAIN"
                expl = f"Split verdict: {n_fail}F / {n_pass}P / {n_unc}U"

            result.findings.append(OracleFinding(
                oracle_type=self.name,
                input_value=inputs[i],
                output_value=outputs[i],
                verdict=final,
                confidence=max(n_fail, n_pass) / max(1, len(verdicts)),
                explanation=expl,
            ))

        result.finalise()
        return result

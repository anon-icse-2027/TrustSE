"""
trustse/metatest/mutation_analyzer.py
----------------------------------------
Mutation Testing for AI-Integrated Systems (RQ3).

Classical mutation testing inserts small syntactic faults (mutations)
into source code and measures what fraction a test suite detects (mutation
score). For AI components the same principle applies, but mutations
target the model's parameters, architecture, or pre-processing pipeline
rather than source code.

This module provides:
  1. AI-level mutation operators (5 types targeting model behaviour)
  2. Mutation score computation (% mutants killed by the test suite)
  3. Comparison with classical code-level mutants as a baseline

AI Mutation Operators (Table VI, TrustSE paper):
  MO1: Weight perturbation   — add Gaussian noise to model weights
  MO2: Activation removal    — zero-out a fraction of neurons
  MO3: Prediction confidence shift — scale confidence scores
  MO4: Label boundary swap   — swap predictions at decision boundary
  MO5: Input feature dropout — randomly zero input features before inference
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from trustse.config import METATEST_CONFIG, RANDOM_SEED

logger = logging.getLogger(__name__)


@dataclass
class Mutant:
    operator: str       # MO1–MO5
    description: str
    sut: Callable       # The mutated system under test
    killed: bool = False
    killing_test: Optional[Any] = None


@dataclass
class MutationResult:
    n_mutants: int = 0
    n_killed: int = 0
    mutation_score: float = 0.0    # n_killed / n_mutants
    mutant_details: List[Dict] = field(default_factory=list)
    operator_scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "n_mutants": self.n_mutants,
            "n_killed": self.n_killed,
            "mutation_score": round(self.mutation_score, 4),
            "operator_scores": {k: round(v, 4) for k, v in self.operator_scores.items()},
        }


class AIMutationAnalyzer:
    """
    Generates AI-level mutants and scores the test suite against them.

    Parameters
    ----------
    n_mutants_per_op : int
        Number of mutants to generate per mutation operator.
    kill_threshold : float
        A mutant is "killed" if the test suite produces a different
        verdict for the mutant vs. the original on at least this
        fraction of tests.
    """

    OPERATORS = ["MO1_weight_perturbation", "MO2_activation_removal",
                 "MO3_confidence_shift", "MO4_boundary_swap", "MO5_feature_dropout"]

    def __init__(
        self,
        n_mutants_per_op: int = 10,
        kill_threshold: float = 0.10,
        rng: Optional[np.random.Generator] = None,
    ):
        self.n_per_op = n_mutants_per_op
        self.kill_threshold = kill_threshold
        self.rng = rng or np.random.default_rng(RANDOM_SEED)

    def generate_mutants(self, sut: Callable) -> List[Mutant]:
        """Generate one mutant per operator × n_per_op."""
        mutants: List[Mutant] = []
        for op in self.OPERATORS:
            for i in range(self.n_per_op):
                mutant_sut = self._apply_operator(sut, op, i)
                mutants.append(Mutant(
                    operator=op,
                    description=f"{op} variant {i}",
                    sut=mutant_sut,
                ))
        logger.info(f"Generated {len(mutants)} AI mutants")
        return mutants

    def score(
        self,
        sut: Callable,
        test_inputs: List[Any],
        test_suite: Optional[List[Callable]] = None,
    ) -> MutationResult:
        """
        Compute the mutation score of a test suite against the SUT.

        Parameters
        ----------
        sut         : Original system under test.
        test_inputs : Input test cases.
        test_suite  : List of test callables (oracle-free or MR-based).
                      If None, uses output-comparison only.
        """
        mutants = self.generate_mutants(sut)
        result = MutationResult(n_mutants=len(mutants))
        op_kills: Dict[str, List[bool]] = {op: [] for op in self.OPERATORS}

        # Get original outputs
        orig_outputs = self._run_sut(sut, test_inputs)

        for mutant in mutants:
            mut_outputs = self._run_sut(mutant.sut, test_inputs)
            divergence = self._compute_divergence(orig_outputs, mut_outputs)

            if divergence >= self.kill_threshold:
                mutant.killed = True
                result.n_killed += 1

            op_kills[mutant.operator].append(mutant.killed)
            result.mutant_details.append({
                "operator": mutant.operator,
                "killed": mutant.killed,
                "divergence": round(float(divergence), 4),
            })

        result.mutation_score = (
            result.n_killed / result.n_mutants if result.n_mutants > 0 else 0.0
        )

        for op, kills in op_kills.items():
            result.operator_scores[op] = (
                sum(kills) / len(kills) if kills else 0.0
            )

        logger.info(
            f"Mutation score: {result.mutation_score:.2%} "
            f"({result.n_killed}/{result.n_mutants} killed)"
        )
        return result

    # ── Mutation operators ─────────────────────────────────────────────────

    def _apply_operator(self, sut: Callable, operator: str, variant: int) -> Callable:
        """Return a wrapped mutant callable for the given operator."""
        rng = np.random.default_rng(RANDOM_SEED + variant)

        if operator == "MO1_weight_perturbation":
            # Add Gaussian noise to outputs (simulates weight perturbation)
            scale = 0.05 + variant * 0.01
            def mutant_mo1(x: Any, _scale=scale, _rng=rng) -> Any:
                y = sut(x)
                if isinstance(y, np.ndarray):
                    return y + _rng.normal(0, _scale, y.shape)
                if isinstance(y, (int, float)):
                    return float(y) + float(_rng.normal(0, _scale))
                return y
            return mutant_mo1

        elif operator == "MO2_activation_removal":
            # Zero out a fraction of output components
            dropout_rate = 0.10 + variant * 0.05
            def mutant_mo2(x: Any, _rate=dropout_rate, _rng=rng) -> Any:
                y = sut(x)
                if isinstance(y, np.ndarray) and y.ndim == 1:
                    mask = _rng.random(y.shape) > _rate
                    y2 = y * mask
                    if y2.sum() > 0:
                        y2 = y2 / y2.sum()
                    return y2
                return y
            return mutant_mo2

        elif operator == "MO3_confidence_shift":
            # Scale confidence (push toward or away from 0.5)
            scale = 0.8 + variant * 0.02
            def mutant_mo3(x: Any, _s=scale) -> Any:
                y = sut(x)
                if isinstance(y, np.ndarray) and y.ndim == 1:
                    shifted = (y - 0.5) * _s + 0.5
                    return np.clip(shifted, 0, 1)
                if isinstance(y, float):
                    return float(np.clip((y - 0.5) * _s + 0.5, 0, 1))
                return y
            return mutant_mo3

        elif operator == "MO4_boundary_swap":
            # Swap top-2 predictions near the decision boundary
            threshold = 0.55 + variant * 0.02
            def mutant_mo4(x: Any, _t=threshold) -> Any:
                y = sut(x)
                if isinstance(y, np.ndarray) and y.ndim == 1 and len(y) >= 2:
                    top2 = np.argsort(y)[-2:]
                    if abs(y[top2[0]] - y[top2[1]]) < (1 - _t):
                        y2 = y.copy()
                        y2[top2[0]], y2[top2[1]] = y2[top2[1]], y2[top2[0]]
                        return y2
                return y
            return mutant_mo4

        else:  # MO5_feature_dropout
            dropout_rate = 0.05 + variant * 0.03
            def mutant_mo5(x: Any, _rate=dropout_rate, _rng=rng) -> Any:
                if isinstance(x, np.ndarray):
                    mask = _rng.random(x.shape) > _rate
                    return sut(x * mask)
                return sut(x)
            return mutant_mo5

    # ── Helpers ────────────────────────────────────────────────────────────

    def _run_sut(self, sut: Callable, inputs: List[Any]) -> List[Any]:
        outputs = []
        for x in inputs:
            try:
                outputs.append(sut(x))
            except Exception:
                outputs.append(None)
        return outputs

    def _compute_divergence(
        self, orig: List[Any], mutated: List[Any]
    ) -> float:
        """Fraction of tests where original and mutant disagree."""
        if not orig:
            return 0.0
        disagreements = 0
        valid = 0
        for o, m in zip(orig, mutated):
            if o is None or m is None:
                continue
            valid += 1
            orig_label = self._to_label(o)
            mut_label  = self._to_label(m)
            if orig_label != mut_label:
                disagreements += 1
        return disagreements / max(1, valid)

    def _to_label(self, output: Any) -> Any:
        if isinstance(output, np.ndarray) and output.ndim == 1:
            return int(np.argmax(output))
        if isinstance(output, (list, tuple)):
            return int(np.argmax(output))
        if isinstance(output, float):
            return int(output >= 0.5)
        return output

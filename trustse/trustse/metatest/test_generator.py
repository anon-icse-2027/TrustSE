"""
trustse/metatest/test_generator.py
-------------------------------------
Automated test-case generation for AI-integrated systems.

Generates diverse test inputs covering:
  - Boundary values (min, max, near-boundary)
  - Equivalence partitions
  - Adversarial perturbations
  - Distribution shift samples
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from trustse.config import RANDOM_SEED


@dataclass
class GeneratedTestCase:
    input_value: Any
    generation_strategy: str
    expected_property: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


class TestGenerator:
    """
    Generates test inputs for AI system under test.

    Strategies:
      boundary    – inputs near known decision boundaries
      adversarial – gradient-sign perturbations (FGSM-style)
      partition   – equivalence class representatives
      random      – uniform random baseline
    """

    def __init__(
        self,
        input_dim: int = 10,
        n_classes: int = 2,
        rng: Optional[np.random.Generator] = None,
    ):
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.rng = rng or np.random.default_rng(RANDOM_SEED)

    def generate(
        self,
        n_tests: int = 100,
        strategies: Optional[List[str]] = None,
    ) -> List[GeneratedTestCase]:
        strategies = strategies or ["boundary", "adversarial", "partition", "random"]
        per_strategy = max(1, n_tests // len(strategies))
        cases: List[GeneratedTestCase] = []

        for strat in strategies:
            fn = getattr(self, f"_generate_{strat}", self._generate_random)
            cases.extend(fn(per_strategy))

        return cases[:n_tests]

    def _generate_boundary(self, n: int) -> List[GeneratedTestCase]:
        cases = []
        for _ in range(n):
            x = self.rng.normal(0, 0.1, self.input_dim)   # near-zero boundary
            cases.append(GeneratedTestCase(x, "boundary", "label_stability_near_boundary"))
        return cases

    def _generate_adversarial(self, n: int) -> List[GeneratedTestCase]:
        cases = []
        for _ in range(n):
            x = self.rng.normal(0, 1, self.input_dim)
            sign = np.sign(self.rng.normal(0, 1, self.input_dim))
            x_adv = x + 0.1 * sign
            cases.append(GeneratedTestCase(x_adv, "adversarial", "robustness"))
        return cases

    def _generate_partition(self, n: int) -> List[GeneratedTestCase]:
        cases = []
        partitions = [
            self.rng.normal(-2, 0.3, self.input_dim),
            self.rng.normal(0,  0.3, self.input_dim),
            self.rng.normal(+2, 0.3, self.input_dim),
        ]
        for i in range(n):
            x = partitions[i % len(partitions)].copy()
            x += self.rng.normal(0, 0.05, self.input_dim)
            cases.append(GeneratedTestCase(x, "partition", "equivalence_class"))
        return cases

    def _generate_random(self, n: int) -> List[GeneratedTestCase]:
        return [
            GeneratedTestCase(self.rng.normal(0, 1, self.input_dim), "random")
            for _ in range(n)
        ]

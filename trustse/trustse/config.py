"""
trustse/config.py
------------------
Global configuration, hyperparameters, and constants for TrustSE.
All experiment settings that affect results MUST live here so that
every run is deterministic and reproducible.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# ── Repository root ────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"

for _d in (DATA_DIR, RESULTS_DIR, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(exist_ok=True)

# ── Reproducibility ────────────────────────────────────────────────────────
RANDOM_SEED: int = 42

# ── TrustScore weights (calibrated on TRAB-train split) ───────────────────
TRUSTSCORE_WEIGHTS: Dict[str, float] = {
    "syntactic":   0.20,
    "semantic":    0.15,
    "api_validity": 0.20,
    "security":    0.18,
    "testability": 0.10,
    "behavioral":  0.12,
    "style":       0.05,
}

# Minimum score below which a warning flag is emitted per dimension
TRUSTSCORE_FLAG_THRESHOLDS: Dict[str, float] = {
    "syntactic":   0.90,
    "semantic":    0.50,
    "api_validity": 0.70,
    "security":    0.80,
    "testability": 0.40,
    "behavioral":  0.60,
    "style":       0.30,
}

# ── Security scanner CWE rule set ─────────────────────────────────────────
SECURITY_RULES: List[str] = [
    "sql_injection",        # CWE-89
    "hardcoded_password",   # CWE-259
    "hardcoded_key",        # CWE-321
    "eval_exec",            # CWE-95
    "command_injection",    # CWE-78
    "path_traversal",       # CWE-22
    "xxe",                  # CWE-611
    "open_redirect",        # CWE-601
    "insecure_random",      # CWE-330
    "weak_crypto",          # CWE-326
    "debug_enabled",        # CWE-489
    "assert_used",          # CWE-617
]

SECURITY_SEVERITY_WEIGHTS: Dict[str, float] = {
    "HIGH":   1.00,
    "MEDIUM": 0.55,
    "LOW":    0.20,
}

# ── Hallucination detector ─────────────────────────────────────────────────
# These stdlib modules are always available; third-party imports get checked
STDLIB_MODULES: List[str] = [
    "os", "sys", "re", "math", "json", "csv", "io", "abc", "ast",
    "collections", "copy", "datetime", "enum", "functools", "glob",
    "hashlib", "heapq", "http", "importlib", "inspect", "itertools",
    "logging", "operator", "pathlib", "pickle", "queue", "random",
    "shutil", "signal", "socket", "sqlite3", "statistics", "string",
    "struct", "subprocess", "tempfile", "textwrap", "threading", "time",
    "traceback", "typing", "unittest", "urllib", "uuid", "warnings",
    "weakref", "xml", "zipfile",
]

# ── MetaTest-AI ────────────────────────────────────────────────────────────
METATEST_CONFIG = {
    "n_perturbations": 50,        # perturbations per source test case
    "noise_scale": 0.05,          # relative noise for numeric inputs
    "mr_violation_threshold": 0.05,  # allowable output deviation
    "coverage_k_sections": 3,     # k for k-multisection neuron coverage
    "mutation_operators": [
        "negate_condition",
        "swap_comparison",
        "remove_boundary_check",
        "change_numeric_literal",
        "swap_logical_operator",
    ],
}

# ── Trust calibration model ────────────────────────────────────────────────
CALIBRATION_CONFIG = {
    "prior_alpha": 1.0,           # Beta prior: successes
    "prior_beta": 1.0,            # Beta prior: failures
    "expertise_levels": ["novice", "intermediate", "expert"],
    "expertise_priors": {         # mean trust priors by expertise
        "novice":       0.65,
        "intermediate": 0.72,
        "expert":       0.78,
    },
    "ece_n_bins": 10,             # bins for Expected Calibration Error
    "min_interactions_for_profile": 5,
}

# ── Dataset (TRAB) ─────────────────────────────────────────────────────────
TRAB_CONFIG = {
    "n_repos_target": 500,
    "min_repo_stars": 50,
    "min_ai_commit_ratio": 0.05,
    # ── Split fractions ───────────────────────────────────────────────────
    # DEFAULT (original ICSE run, n_test=90 from 598 total):
    #   "train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15
    #
    # EXPANDED (recommended re-run, n_test≈299 from 598 total):
    #   Val dropped — TrustSE uses no training so val is unused.
    #   Doubles statistical power on RQ1. Same annotation cost.
    "train_ratio": 0.50,
    "val_ratio":   0.00,
    "test_ratio":  0.50,
    "languages": ["python", "java", "javascript", "typescript", "go"],
    "ai_commit_keywords": [
        "copilot", "chatgpt", "gpt-4", "claude", "cursor",
        "ai-generated", "llm", "codex",
    ],
}

# ── Evaluation ─────────────────────────────────────────────────────────────
EVAL_CONFIG = {
    "significance_level": 0.05,
    "n_bootstrap": 10_000,
    "bootstrap_ci": 0.95,
    "effect_size_thresholds": {   # Cohen's d / Cliff's delta
        "negligible": 0.20,
        "small":      0.50,
        "medium":     0.80,
        "large":      float("inf"),
    },
    "cross_validation_folds": 10,
}

# ── RQ1-specific ───────────────────────────────────────────────────────────
RQ1_CONFIG = {
    "defect_window_days": 90,     # look-ahead window for defect collection
    "min_defects_per_repo": 3,
    "ablation_combinations": [    # dimension subsets for ablation
        ["syntactic"],
        ["syntactic", "api_validity"],
        ["syntactic", "api_validity", "security"],
        ["syntactic", "api_validity", "security", "semantic"],
        ["syntactic", "api_validity", "security", "semantic", "testability"],
        ["syntactic", "api_validity", "security", "semantic", "testability", "behavioral"],
        ["syntactic", "api_validity", "security", "semantic", "testability", "behavioral", "style"],
    ],
}

# ── RQ2-specific ───────────────────────────────────────────────────────────
RQ2_CONFIG = {
    "n_developers": 60,
    "n_expertise_per_group": 20,
    "expertise_levels": ["novice", "intermediate", "expert"],
    "n_tasks_per_session": 8,
    "session_duration_minutes": 90,
    "trust_rating_scale": 5,      # Likert scale
    "longitudinal_months": 6,
}

# ── RQ3-specific ───────────────────────────────────────────────────────────
RQ3_CONFIG = {
    "n_ai_systems": 20,
    "n_seeded_faults": 50,
    "fault_types": [
        "boundary_violation",
        "distribution_shift",
        "adversarial_input",
        "class_imbalance_failure",
        "regression_discontinuity",
    ],
    "baseline_techniques": [
        "statement_coverage",
        "branch_coverage",
        "random_testing",
        "boundary_testing",
    ],
}


@dataclass
class ExperimentConfig:
    """Per-run experiment configuration snapshot for reproducibility."""
    seed: int = RANDOM_SEED
    trustscore_weights: Dict[str, float] = field(
        default_factory=lambda: TRUSTSCORE_WEIGHTS.copy()
    )
    metatest: Dict = field(default_factory=lambda: METATEST_CONFIG.copy())
    calibration: Dict = field(default_factory=lambda: CALIBRATION_CONFIG.copy())
    eval: Dict = field(default_factory=lambda: EVAL_CONFIG.copy())
    notes: str = ""

    def save(self, path: Path) -> None:
        import json
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2, default=str)

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        import json
        with open(path) as f:
            data = json.load(f)
        return cls(**data)


def load_yaml_config(path: str) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)

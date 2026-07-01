"""
trustse/calibration/calibration_metrics.py
---------------------------------------------
Extended calibration metrics beyond ECE/MCE (already in trust_model.py).

Provides:
  - Reliability diagram data (confidence vs. accuracy)
  - Calibration sharpness (variance of confidence distribution)
  - Resolution (variance of per-bin accuracy)
  - Brier score decomposition (reliability + resolution + uncertainty)
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np


def brier_decomposition(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Decompose Brier score into reliability, resolution, uncertainty.

    Brier = Reliability - Resolution + Uncertainty

    Parameters
    ----------
    probabilities : np.ndarray, shape (n_samples,), dtype float64
        Predicted probability of the positive class; must lie in [0, 1].
    labels : np.ndarray, shape (n_samples,), dtype int
        Ground-truth binary labels {0, 1}.
    n_bins : int
        Number of equal-width calibration bins.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if probabilities.ndim != 1 or labels.ndim != 1:
        raise ValueError(
            f"brier_decomposition expects 1-D arrays; "
            f"got probabilities.shape={probabilities.shape}, labels.shape={labels.shape}"
        )
    if probabilities.shape != labels.shape:
        raise ValueError(
            f"probabilities and labels must have the same length; "
            f"got {probabilities.shape} vs {labels.shape}"
        )
    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("probabilities must all lie in [0, 1]")
    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError("labels must be binary (0 or 1)")
    n = len(labels)
    base_rate = labels.mean()

    brier = float(np.mean((probabilities - labels) ** 2))
    uncertainty = float(base_rate * (1 - base_rate))

    bin_edges = np.linspace(0, 1, n_bins + 1)
    reliability = 0.0
    resolution  = 0.0

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (probabilities >= lo) & (probabilities < hi)
        if not mask.any():
            continue
        n_b = mask.sum()
        conf_b = float(probabilities[mask].mean())
        acc_b  = float(labels[mask].mean())
        reliability += (n_b / n) * (conf_b - acc_b) ** 2
        resolution  += (n_b / n) * (acc_b - base_rate) ** 2

    return {
        "brier_score":  round(brier, 5),
        "reliability":  round(reliability, 5),
        "resolution":   round(resolution, 5),
        "uncertainty":  round(uncertainty, 5),
    }


def calibration_sharpness(probabilities: np.ndarray) -> float:
    """
    Sharpness = variance of predicted probabilities.
    Higher = model is more decisive (but not necessarily more calibrated).
    """
    return float(np.var(np.asarray(probabilities, dtype=float)))


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Standalone ECE computation (standalone version of trust_model.compute_ece)."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int)
    n = len(p)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bins + 1)[:-1],
                      np.linspace(0, 1, n_bins + 1)[1:]):
        mask = (p >= lo) & (p < hi)
        if not mask.any():
            continue
        ece += (mask.sum() / n) * abs(p[mask].mean() - y[mask].mean())
    return float(ece)

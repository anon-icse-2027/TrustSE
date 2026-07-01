"""
trustse/evaluation/statistical_tests.py
------------------------------------------
Comprehensive statistical testing framework for TrustSE experiments.

All significance tests, effect sizes, and confidence intervals used in the
paper are computed here. This ensures reproducibility and allows reviewers
to verify every statistical claim by running the evaluation scripts.

Methods implemented:
  - Wilcoxon signed-rank test (paired samples, non-parametric)
  - Mann-Whitney U test (unpaired, non-parametric)
  - Friedman test (multiple related groups)
  - Nemenyi post-hoc test (pairwise follow-up to Friedman)
  - Cliff's delta (non-parametric effect size)
  - Cohen's d (parametric effect size for reference)
  - Bonferroni and Benjamini-Hochberg multiple testing corrections
  - Bootstrap confidence intervals (BCa method)
  - Point-biserial correlation (score vs. binary outcome)

Reference: Section 5, TrustSE paper.
Follows reporting standards of Arcuri & Briand, ICSE 2011.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats
from scipy.stats import (
    wilcoxon,
    mannwhitneyu,
    friedmanchisquare,
    pointbiserialr,
    shapiro,
    normaltest,
)

from trustse.config import EVAL_CONFIG, RANDOM_SEED

logger = logging.getLogger(__name__)


# ── Result containers ──────────────────────────────────────────────────────

@dataclass
class TestResult:
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    effect_size: float
    effect_magnitude: str      # negligible | small | medium | large
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    n: int = 0
    interpretation: str = ""

    def to_dict(self) -> Dict:
        return {
            "test": self.test_name,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 4),
            "significant": self.significant,
            "effect_size": round(self.effect_size, 4),
            "effect_magnitude": self.effect_magnitude,
            "ci": [round(self.ci_low, 4), round(self.ci_high, 4)],
            "n": self.n,
        }


@dataclass
class MultipleTestResult:
    individual_results: List[TestResult]
    corrected_p_values: List[float]
    significant_after_correction: List[bool]
    correction_method: str

    def to_dict(self) -> List[Dict]:
        out = []
        for res, p_corr, sig_corr in zip(
            self.individual_results,
            self.corrected_p_values,
            self.significant_after_correction,
        ):
            d = res.to_dict()
            d["p_corrected"] = round(p_corr, 4)
            d["significant_corrected"] = sig_corr
            out.append(d)
        return out


# ── Main API ──────────────────────────────────────────────────────────────

class StatisticalAnalyzer:
    """
    One-stop shop for all statistical tests used in TrustSE.

    Parameters
    ----------
    alpha : float
        Significance level (default 0.05).
    n_bootstrap : int
        Bootstrap replicates for CI computation (default 10,000).
    seed : int
        Random seed for bootstrap reproducibility.
    """

    def __init__(
        self,
        alpha: float = EVAL_CONFIG["significance_level"],
        n_bootstrap: int = EVAL_CONFIG["n_bootstrap"],
        seed: int = RANDOM_SEED,
    ):
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(seed)

    # ── Core tests ──────────────────────────────────────────────────────────

    def wilcoxon_test(
        self,
        x: np.ndarray,
        y: np.ndarray,
        alternative: str = "two-sided",
    ) -> TestResult:
        """
        Wilcoxon signed-rank test for paired samples.

        Used when comparing TrustSE against a baseline on the same
        code snippets (RQ1 paired comparison, Table II).

        Parameters
        ----------
        x, y : array-like, shape (n_samples,)
            Paired continuous measurements. Both must be 1-D and equal length.
        alternative : {"two-sided", "less", "greater"}
        """
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError(
                f"wilcoxon_test requires 1-D arrays; got x.ndim={x.ndim}, y.ndim={y.ndim}"
            )
        if len(x) != len(y):
            raise ValueError(
                f"Paired test requires equal-length arrays; got len(x)={len(x)}, len(y)={len(y)}"
            )
        if len(x) < 5:
            raise ValueError(
                f"Wilcoxon test requires n ≥ 5 non-tied pairs; got n={len(x)}"
            )
        d = x - y
        d = d[d != 0]   # Remove ties
        if len(d) < 5:
            warnings.warn(f"Only {len(d)} non-tied pairs — test unreliable")

        stat, p = wilcoxon(d, alternative=alternative)
        eff = cliffs_delta(x, y)
        ci_low, ci_high = self.bootstrap_ci(x - y, np.median)

        return TestResult(
            test_name="Wilcoxon signed-rank",
            statistic=float(stat),
            p_value=float(p),
            significant=bool(p < self.alpha),
            effect_size=eff,
            effect_magnitude=effect_magnitude_cliffs(eff),
            ci_low=ci_low,
            ci_high=ci_high,
            n=len(x),
            interpretation=self._interpret_wilcoxon(p, eff, alternative),
        )

    def mann_whitney_test(
        self,
        x: np.ndarray,
        y: np.ndarray,
        alternative: str = "two-sided",
    ) -> TestResult:
        """
        Mann-Whitney U test for independent samples.

        Used when comparing across developer expertise groups (RQ2).
        """
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        stat, p = mannwhitneyu(x, y, alternative=alternative)
        eff = cliffs_delta(x, y)
        ci_low, ci_high = self.bootstrap_ci(x, np.median)

        return TestResult(
            test_name="Mann-Whitney U",
            statistic=float(stat),
            p_value=float(p),
            significant=p < self.alpha,
            effect_size=eff,
            effect_magnitude=effect_magnitude_cliffs(eff),
            ci_low=ci_low,
            ci_high=ci_high,
            n=len(x) + len(y),
        )

    def friedman_test(
        self,
        groups: List[np.ndarray],
        group_names: Optional[List[str]] = None,
    ) -> TestResult:
        """
        Friedman test for multiple related groups (non-parametric ANOVA).

        Used when comparing TrustSE against k baselines simultaneously
        on the same dataset (RQ1, Table III — 7 techniques × TRAB-test).
        """
        stat, p = friedmanchisquare(*groups)
        n = len(groups[0])
        # Kendall's W as effect size for Friedman
        k = len(groups)
        W = stat / (n * (k - 1))   # Kendall's coefficient of concordance

        return TestResult(
            test_name="Friedman",
            statistic=float(stat),
            p_value=float(p),
            significant=p < self.alpha,
            effect_size=float(W),
            effect_magnitude=effect_magnitude_kendall_w(W),
            n=n,
            interpretation=f"Kendall W={W:.3f}; reject H0 of equal distributions: {p < self.alpha}",
        )

    def point_biserial(
        self,
        scores: np.ndarray,
        binary_outcome: np.ndarray,
    ) -> TestResult:
        """
        Point-biserial correlation: how well does a continuous score
        predict a binary outcome (e.g. TrustScore → defect_introduced).

        RQ1: correlation between TrustScore and observed defect rate.
        """
        scores = np.asarray(scores, dtype=float)
        binary_outcome = np.asarray(binary_outcome, dtype=int)
        r, p = pointbiserialr(binary_outcome, scores)
        return TestResult(
            test_name="Point-biserial correlation",
            statistic=float(r),
            p_value=float(p),
            significant=p < self.alpha,
            effect_size=float(abs(r)),
            effect_magnitude=effect_magnitude_r(abs(r)),
            n=len(scores),
        )

    # ── Multiple testing correction ────────────────────────────────────────

    def bonferroni_correction(
        self, results: List[TestResult]
    ) -> MultipleTestResult:
        """Bonferroni correction: α_adj = α / m"""
        m = len(results)
        corrected_p = [min(1.0, r.p_value * m) for r in results]
        sig_corrected = [p < self.alpha for p in corrected_p]
        return MultipleTestResult(
            individual_results=results,
            corrected_p_values=corrected_p,
            significant_after_correction=sig_corrected,
            correction_method="Bonferroni",
        )

    def bh_correction(
        self, results: List[TestResult]
    ) -> MultipleTestResult:
        """
        Benjamini-Hochberg correction (FDR control).

        More powerful than Bonferroni when many tests are performed.
        Used for the ablation study (RQ1, Section 5.4).
        """
        m = len(results)
        p_values = [r.p_value for r in results]
        order = np.argsort(p_values)
        corrected_p = np.ones(m)
        prev = 1.0
        for i in range(m - 1, -1, -1):
            rank = order[i]
            adj = min(prev, p_values[rank] * m / (i + 1))
            corrected_p[rank] = adj
            prev = adj
        sig_corrected = [float(p) < self.alpha for p in corrected_p]
        return MultipleTestResult(
            individual_results=results,
            corrected_p_values=list(corrected_p.astype(float)),
            significant_after_correction=sig_corrected,
            correction_method="Benjamini-Hochberg",
        )

    # ── Bootstrap confidence intervals ─────────────────────────────────────

    def bootstrap_ci(
        self,
        data: np.ndarray,
        statistic: callable = np.mean,
        ci: float = EVAL_CONFIG["bootstrap_ci"],
    ) -> Tuple[float, float]:
        """
        Bias-corrected and accelerated (BCa) bootstrap CI.

        Falls back to percentile bootstrap when BCa is numerically degenerate
        (e.g. all data values identical, producing z₀ = ±∞).

        References: Efron & Tibshirani (1994), Introduction to the Bootstrap.
        """
        data = np.asarray(data, dtype=float)
        if data.ndim != 1:
            raise ValueError(
                f"bootstrap_ci requires a 1-D array; got shape {data.shape}"
            )
        if not 0 < ci < 1:
            raise ValueError(f"ci must be in (0, 1); got {ci}")
        n = len(data)
        if n < 2:
            obs = statistic(data)
            return float(obs), float(obs)

        obs = statistic(data)

        # Degenerate case: constant data has zero variance.
        # CI is a point estimate; BCa would produce z0 = -inf.
        if np.ptp(data) < 1e-10:
            return float(obs), float(obs)

        # Bootstrap replicates
        boot_stats = np.array([
            statistic(self.rng.choice(data, size=n, replace=True))
            for _ in range(self.n_bootstrap)
        ])

        # Degenerate case: all replicates equal obs (e.g. median on majority ties)
        if np.ptp(boot_stats) < 1e-10:
            return float(obs), float(obs)

        # Bias correction z₀ — guard against p_below ∈ {0, 1}
        p_below = float(np.mean(boot_stats < obs))
        p_below_clamped = np.clip(p_below, 1e-6, 1 - 1e-6)
        z0 = float(stats.norm.ppf(p_below_clamped))

        # Acceleration (jackknife)
        jack = np.array([statistic(np.delete(data, i)) for i in range(n)])
        jack_mean = jack.mean()
        num   = float(np.sum((jack_mean - jack) ** 3))
        denom = float(6 * (np.sum((jack_mean - jack) ** 2) ** 1.5))
        acc   = num / denom if abs(denom) > 1e-12 else 0.0

        alpha2 = (1 - ci) / 2
        z_low  = float(stats.norm.ppf(alpha2))
        z_high = float(stats.norm.ppf(1 - alpha2))

        def bca_quantile(z_alpha: float) -> float:
            """Return clamped BCa quantile; falls back to percentile if degenerate."""
            numer = z0 + z_alpha
            denom_bca = 1.0 - acc * numer
            if abs(denom_bca) < 1e-10:
                # Degenerate denominator — use un-corrected percentile position
                return float(stats.norm.cdf(z0 + z_alpha))
            z_adj = z0 + numer / denom_bca
            return float(np.clip(stats.norm.cdf(z_adj), 0.001, 0.999))

        lo = float(np.quantile(boot_stats, bca_quantile(z_low)))
        hi = float(np.quantile(boot_stats, bca_quantile(z_high)))
        return lo, hi

    def bootstrap_test_difference(
        self,
        x: np.ndarray,
        y: np.ndarray,
        statistic: callable = np.mean,
    ) -> Tuple[float, float, float]:
        """
        Bootstrap hypothesis test: H0: statistic(x) = statistic(y).
        Returns (observed_diff, p_value, ci_95).
        """
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        obs_diff = statistic(x) - statistic(y)

        # Permutation test
        combined = np.concatenate([x, y])
        nx = len(x)
        perm_diffs = np.array([
            statistic(combined[self.rng.permutation(len(combined))[:nx]])
            - statistic(combined[self.rng.permutation(len(combined))[nx:]])
            for _ in range(self.n_bootstrap)
        ])
        p_value = float(np.mean(np.abs(perm_diffs) >= abs(obs_diff)))

        ci_lo, ci_hi = self.bootstrap_ci(x - y if len(x) == len(y) else x, statistic)
        return float(obs_diff), p_value, (ci_lo, ci_hi)

    # ── Normality checks (for reporting) ─────────────────────────────────

    def normality_check(self, data: np.ndarray) -> Dict[str, float]:
        """
        Checks normality (Shapiro-Wilk for small n, D'Agostino for large n).
        Used to justify choice of parametric vs. non-parametric tests.
        """
        data = np.asarray(data, dtype=float)
        result = {}
        if len(data) <= 50:
            stat, p = shapiro(data)
            result["test"] = "Shapiro-Wilk"
        else:
            stat, p = normaltest(data)
            result["test"] = "D'Agostino-Pearson"
        result["statistic"] = float(stat)
        result["p_value"] = float(p)
        result["is_normal"] = p >= 0.05
        return result

    # ── Descriptive statistics ─────────────────────────────────────────────

    def describe(self, data: np.ndarray) -> Dict[str, float]:
        data = np.asarray(data, dtype=float)
        ci_lo, ci_hi = self.bootstrap_ci(data, np.mean)
        return {
            "n":       int(len(data)),
            "mean":    float(np.mean(data)),
            "median":  float(np.median(data)),
            "std":     float(np.std(data, ddof=1)),
            "iqr":     float(np.percentile(data, 75) - np.percentile(data, 25)),
            "min":     float(data.min()),
            "max":     float(data.max()),
            "p25":     float(np.percentile(data, 25)),
            "p75":     float(np.percentile(data, 75)),
            "ci_low":  float(ci_lo),
            "ci_high": float(ci_hi),
        }

    # ── Helpers ────────────────────────────────────────────────────────────

    def _interpret_wilcoxon(self, p: float, effect: float, alt: str) -> str:
        sig = "significant" if p < self.alpha else "not significant"
        mag = effect_magnitude_cliffs(effect)
        return (
            f"Wilcoxon ({alt}): {sig} at α={self.alpha} "
            f"(p={p:.4f}, Cliff's δ={effect:.3f}, {mag} effect)"
        )


# ── Standalone effect size functions ─────────────────────────────────────

def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cliff's delta (non-parametric effect size).

    δ = (#{x_i > y_j} - #{x_i < y_j}) / (m * n)
    Range: [-1, 1].  |δ| > 0.33 is medium, > 0.47 is large.

    Parameters
    ----------
    x, y : array-like, shape (n_samples,)
        Continuous measurements from two independent groups.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(
            f"cliffs_delta requires 1-D arrays; got x.ndim={x.ndim}, y.ndim={y.ndim}"
        )
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0.0
    # Vectorised computation
    xi = x[:, np.newaxis]
    yi = y[np.newaxis, :]
    greater = float(np.sum(xi > yi))
    less = float(np.sum(xi < yi))
    return (greater - less) / (m * n)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d (parametric effect size). Included for comparison."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(
        ((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1))
        / (nx + ny - 2)
    )
    if pooled_std < 1e-10:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pooled_std)


def effect_magnitude_cliffs(delta: float) -> str:
    """Magnitude labels per Romano et al. (2006)."""
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.330:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def effect_magnitude_r(r: float) -> str:
    """Magnitude for correlation (Cohen 1988)."""
    r = abs(r)
    if r < 0.10:
        return "negligible"
    if r < 0.30:
        return "small"
    if r < 0.50:
        return "medium"
    return "large"


def effect_magnitude_kendall_w(W: float) -> str:
    if W < 0.10:
        return "negligible"
    if W < 0.30:
        return "small"
    if W < 0.50:
        return "medium"
    return "large"


# ── Nemenyi post-hoc test ─────────────────────────────────────────────────

def nemenyi_posthoc(
    groups: List[np.ndarray],
    group_names: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Nemenyi post-hoc pairwise test following a significant Friedman test.
    Returns a symmetric matrix of p-values.
    """
    try:
        import scikit_posthocs as sp
        import pandas as pd
        k = len(groups)
        names = group_names or [str(i) for i in range(k)]
        data = pd.DataFrame({n: g for n, g in zip(names, groups)})
        pmat = sp.posthoc_nemenyi_friedman(data)
        return pmat.values
    except ImportError:
        logger.warning("scikit-posthocs not installed; Nemenyi test unavailable")
        k = len(groups)
        return np.ones((k, k))

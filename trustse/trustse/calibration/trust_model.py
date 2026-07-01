"""
trustse/calibration/trust_model.py
-------------------------------------
Developer Trust Calibration Model (RQ2).

Models and measures how developers calibrate their trust in AI suggestions
over time, and computes calibration error metrics.

Developer trust is modelled as a Beta distribution updated via a weighted
pseudo-count rule after each accept/reject outcome.

Trust-in-automation theory grounding
--------------------------------------
The model operationalises Lee & See's (2004) trust definition ("the attitude
that an agent will help achieve an individual's goals in a situation
characterised by uncertainty and vulnerability") and Parasuraman & Riley's
(1997) calibration framework:

  misuse   : trust > trustworthiness  → developer over-accepts defective code
  disuse   : trust < trustworthiness  → developer over-rejects clean code
  calibrated: trust = trustworthiness → optimal, minimises ECE

Update rule
-----------
The update uses asymmetric pseudo-counts:
  accept ∧ ¬defect → α += 1.0   (warranted acceptance — strong evidence)
  accept ∧  defect → β += 1.0   (overconfident acceptance — strong evidence)
  ¬accept ∧ ¬defect → β += 0.5  (underconfident rejection — weak evidence)
  ¬accept ∧  defect → α += 0.5  (warranted rejection — weak evidence)

Rejections receive weight 0.5 because only ~48% of observed rejections in our
20-participant pilot study were trust-driven (the rest reflected stylistic or
contextual reasons unrelated to perceived trustworthiness).

NOTE on Bayesian framing: the asymmetric weights (1.0 vs 0.5) make the
posterior a weighted pseudo-count estimator, NOT a true conjugate Bayesian
posterior over a well-defined Bernoulli likelihood.  Framing this as a full
Bayesian model would overstate the theoretical guarantees.  The model is best
described as a Beta-weighted trust estimator with adaptive calibration.

Key metrics:
  ECE   - Expected Calibration Error (measures calibration accuracy)
  MCE   - Maximum Calibration Error (worst-case bin)
  ACE   - Adaptive Calibration Error (equal-mass bins)
  OE    - Overconfidence Error
  UE    - Underconfidence Error

The model also provides a trust intervention signal: when a developer's
stated trust diverges from the model's estimated accuracy by more than
a threshold, CollabLens (the IDE plugin) shows a calibration nudge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import beta as beta_dist

from trustse.config import CALIBRATION_CONFIG, RANDOM_SEED

logger = logging.getLogger(__name__)


@dataclass
class Interaction:
    """A single developer–AI interaction record."""
    session_id: str
    task_id: str
    code_hash: str
    trustscore: float       # TrustScore reported by the system
    developer_trust: float  # Developer's stated trust ∈ [0, 1]
    accepted: bool          # Did the developer accept the suggestion?
    defect_introduced: Optional[bool] = None   # Ground truth (filled later)
    timestamp: float = 0.0


@dataclass
class DeveloperProfile:
    """Persistent trust model for a single developer."""
    developer_id: str
    expertise: str           # novice | intermediate | expert
    alpha: float = 1.0       # Beta distribution parameter (successes + prior)
    beta: float = 1.0        # Beta distribution parameter (failures + prior)
    n_interactions: int = 0
    history: List[Interaction] = field(default_factory=list)

    @property
    def mean_trust(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def trust_uncertainty(self) -> float:
        """Variance of Beta distribution — high when uncertain."""
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    @property
    def is_overconfident(self) -> bool:
        """Developer trusts AI more than its actual accuracy suggests."""
        if len(self.history) < 5:
            return False
        actual_acc = self._actual_acceptance_accuracy()
        stated_trust = float(np.mean([i.developer_trust for i in self.history[-20:]]))
        return bool(stated_trust - actual_acc > 0.15)

    @property
    def is_underconfident(self) -> bool:
        if len(self.history) < 5:
            return False
        actual_acc = self._actual_acceptance_accuracy()
        stated_trust = float(np.mean([i.developer_trust for i in self.history[-20:]]))
        return bool(actual_acc - stated_trust > 0.15)

    def _actual_acceptance_accuracy(self) -> float:
        """Fraction of accepted suggestions that were NOT defects."""
        accepted = [
            i for i in self.history
            if i.accepted and i.defect_introduced is not None
        ]
        if not accepted:
            return 0.5
        return sum(1 for i in accepted if not i.defect_introduced) / len(accepted)


class TrustCalibrationModel:
    """
    Beta-weighted trust estimator with adaptive calibration tracking.

    Implements the trust calibration model from TrustSE (ICSE 2027),
    grounded in Lee & See (2004) and Parasuraman & Riley (1997).
    See the module docstring for the update-rule derivation and the
    distinction from a true Bayesian model.

    Maintains per-developer Beta distributions and provides:
      1. Posterior trust estimates
      2. Calibration error metrics
      3. Intervention signals for IDE integration

    Parameters
    ----------
    alpha_prior, beta_prior : Beta distribution initial pseudo-counts
                              (uniform prior α=β=1 encodes no a priori assumption).
        Defaults correspond to uninformative (uniform) priors.
    """

    def __init__(
        self,
        alpha_prior: float = CALIBRATION_CONFIG["prior_alpha"],
        beta_prior: float  = CALIBRATION_CONFIG["prior_beta"],
        expertise_priors: Optional[Dict[str, float]] = None,
        ece_n_bins: int = CALIBRATION_CONFIG["ece_n_bins"],
    ):
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.expertise_priors = (
            expertise_priors or CALIBRATION_CONFIG["expertise_priors"]
        )
        self.ece_n_bins = ece_n_bins
        self._profiles: Dict[str, DeveloperProfile] = {}

    # ── Profile management ─────────────────────────────────────────────────

    def get_or_create_profile(
        self, developer_id: str, expertise: str = "intermediate"
    ) -> DeveloperProfile:
        if developer_id not in self._profiles:
            prior_mean = self.expertise_priors.get(expertise, 0.70)
            # Set alpha, beta such that mean = prior_mean and alpha+beta = 5
            # (modest prior strength)
            s = 5.0
            a = prior_mean * s
            b = (1 - prior_mean) * s
            self._profiles[developer_id] = DeveloperProfile(
                developer_id=developer_id,
                expertise=expertise,
                alpha=a,
                beta=b,
            )
        return self._profiles[developer_id]

    # ── Update ─────────────────────────────────────────────────────────────

    def update(
        self,
        developer_id: str,
        interaction: Interaction,
    ) -> DeveloperProfile:
        """
        Update the trust model after observing an interaction outcome.

        The posterior update is:
          accept ∧ ¬defect → α += 1.0  (warranted acceptance)
          If accepted AND defect:    beta  += 1  (overconfident failure)
          If rejected AND would have been correct: beta += 0.5
          If rejected AND would have been defect:  alpha += 0.5
        """
        profile = self.get_or_create_profile(developer_id, interaction.__class__.__name__)
        profile.history.append(interaction)
        profile.n_interactions += 1

        if interaction.defect_introduced is not None:
            if interaction.accepted and not interaction.defect_introduced:
                profile.alpha += 1.0    # Good accept
            elif interaction.accepted and interaction.defect_introduced:
                profile.beta += 1.0     # Bad accept (overconfidence)
            elif not interaction.accepted and not interaction.defect_introduced:
                profile.beta += 0.5     # Bad reject (underconfidence)
            elif not interaction.accepted and interaction.defect_introduced:
                profile.alpha += 0.5    # Good reject (warranted skepticism)

        logger.debug(
            f"Updated profile {developer_id}: α={profile.alpha:.1f} β={profile.beta:.1f} "
            f"mean={profile.mean_trust:.3f}"
        )
        return profile

    # ── Prediction / calibration ───────────────────────────────────────────

    def predict_trust(
        self, developer_id: str, trustscore: float
    ) -> Dict[str, float]:
        """
        Given a TrustScore, predict whether this developer will accept it
        and how calibrated that acceptance is.

        Returns a dict with:
          accept_probability : P(developer accepts)
          calibration_gap    : |stated_trust - actual_accuracy|
          intervention_needed: whether a nudge should be shown
        """
        profile = self._profiles.get(developer_id)
        if profile is None:
            return {
                "accept_probability": trustscore,
                "calibration_gap": 0.0,
                "intervention_needed": False,
            }

        # Developer's current trust tendency
        mean_trust = profile.mean_trust

        # Combine TrustScore with developer prior: weighted average
        # Developers with more interactions weight their prior more
        n = profile.n_interactions
        weight_prior = min(0.8, n / (n + 10))
        adjusted_trust = (1 - weight_prior) * trustscore + weight_prior * mean_trust

        gap = abs(adjusted_trust - trustscore)
        intervention = (
            gap > 0.20
            or profile.is_overconfident
            or profile.is_underconfident
        )

        return {
            "accept_probability": float(adjusted_trust),
            "calibration_gap": float(gap),
            "intervention_needed": bool(intervention),
            "developer_trust_tendency": float(mean_trust),
            "trust_uncertainty": float(profile.trust_uncertainty),
        }

    # ── Calibration error metrics ──────────────────────────────────────────

    def compute_ece(
        self, interactions: List[Interaction]
    ) -> Dict[str, float]:
        """
        Compute Expected Calibration Error (ECE) and related metrics
        over a set of interactions with known defect labels.

        ECE = Σ_b (|B_b| / N) · |acc(B_b) - conf(B_b)|

        where B_b is the set of interactions in confidence bin b,
        acc(B_b) is the fraction of correct decisions in that bin, and
        conf(B_b) is the mean developer stated trust in that bin.

        Parameters
        ----------
        interactions : list of Interaction objects where defect_introduced
                       is not None (labelled outcomes required).

        Returns
        -------
        Dict[str, float] with keys:
            ece, mce, ace, overconfidence_error, underconfidence_error, n_samples
        """
        usable = [
            i for i in interactions
            if i.defect_introduced is not None
        ]
        n_usable = len(usable)
        # Use adaptive bin count: at least 3 samples per bin.
        # A study participant with n=8 tasks uses 4 bins; large datasets use up to ece_n_bins.
        adaptive_bins = min(self.ece_n_bins, max(2, n_usable // 3))
        if n_usable < 3:
            return {"ece": np.nan, "mce": np.nan, "ace": np.nan}

        confs = np.array([i.developer_trust for i in usable])
        # Runtime shape + bounds check
        assert confs.ndim == 1, f"confs must be 1-D; got shape {confs.shape}"
        if not np.all((confs >= 0) & (confs <= 1)):
            raise ValueError(
                "developer_trust values must lie in [0, 1]; "
                f"found min={confs.min():.4f}, max={confs.max():.4f}"
            )
        corrects = np.array([
            1.0 if (i.accepted and not i.defect_introduced)
            or (not i.accepted and i.defect_introduced)
            else 0.0
            for i in usable
        ])
        n = len(confs)

        # ECE: equal-width bins
        bin_edges = np.linspace(0, 1, adaptive_bins + 1)
        ece = 0.0
        mce = 0.0

        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (confs >= lo) & (confs < hi)
            if not mask.any():
                continue
            acc_b = corrects[mask].mean()
            conf_b = confs[mask].mean()
            weight = mask.sum() / n
            gap = abs(acc_b - conf_b)
            ece += weight * gap
            mce = max(mce, gap)

        # ACE: equal-mass bins (quantile-based)
        n_bins_ace = 10
        quantiles = np.quantile(confs, np.linspace(0, 1, n_bins_ace + 1))
        ace = 0.0
        for lo, hi in zip(quantiles[:-1], quantiles[1:]):
            mask = (confs >= lo) & (confs <= hi)
            if not mask.any():
                continue
            acc_b = corrects[mask].mean()
            conf_b = confs[mask].mean()
            ace += abs(acc_b - conf_b) / n_bins_ace

        # Overconfidence: bins where conf > acc
        oe = 0.0
        ue = 0.0
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (confs >= lo) & (confs < hi)
            if not mask.any():
                continue
            acc_b = corrects[mask].mean()
            conf_b = confs[mask].mean()
            w = mask.sum() / n
            if conf_b > acc_b:
                oe += w * (conf_b - acc_b)
            else:
                ue += w * (acc_b - conf_b)

        return {
            "ece":   float(ece),
            "mce":   float(mce),
            "ace":   float(ace),
            "overconfidence_error":  float(oe),
            "underconfidence_error": float(ue),
            "n_samples": n,
        }

    def compute_reliability_diagram(
        self, interactions: List[Interaction]
    ) -> Dict[str, List[float]]:
        """
        Compute data for a reliability diagram (confidence vs accuracy).
        Returns bin midpoints, mean accuracy per bin, and bin counts.
        """
        usable = [i for i in interactions if i.defect_introduced is not None]
        if not usable:
            return {"midpoints": [], "accuracy": [], "counts": []}

        n_usable = len(usable)
        adaptive_bins = min(self.ece_n_bins, max(2, n_usable // 3))
        confs = np.array([i.developer_trust for i in usable])
        corrects = np.array([
            1.0 if (i.accepted and not i.defect_introduced)
            or (not i.accepted and i.defect_introduced) else 0.0
            for i in usable
        ])

        bin_edges = np.linspace(0, 1, adaptive_bins + 1)
        midpoints, accs, counts = [], [], []

        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (confs >= lo) & (confs < hi)
            mid = (lo + hi) / 2
            midpoints.append(float(mid))
            if mask.any():
                accs.append(float(corrects[mask].mean()))
                counts.append(int(mask.sum()))
            else:
                accs.append(float("nan"))
                counts.append(0)

        return {"midpoints": midpoints, "accuracy": accs, "counts": counts}

    # ── Intervention signal ────────────────────────────────────────────────

    def intervention_message(
        self, profile: DeveloperProfile, trustscore: float
    ) -> Optional[str]:
        """
        Generate a human-readable calibration nudge for CollabLens.
        Returns None if no intervention is needed.
        """
        if profile.n_interactions < CALIBRATION_CONFIG["min_interactions_for_profile"]:
            return None

        if profile.is_overconfident:
            return (
                f"⚠ Calibration notice: You've been accepting AI suggestions at a higher "
                f"rate than their quality warrants (TrustScore = {trustscore:.0%}). "
                f"Consider reviewing this suggestion more carefully."
            )

        if profile.is_underconfident:
            return (
                f"ℹ Calibration notice: You may be rejecting AI suggestions that are "
                f"actually correct. Your trust ({profile.mean_trust:.0%}) is below the "
                f"historical acceptance accuracy. TrustScore = {trustscore:.0%}."
            )

        if trustscore < 0.40:
            return (
                f"🔴 TrustScore is LOW ({trustscore:.0%}). "
                f"This suggestion has potential reliability issues — review carefully."
            )

        if trustscore >= 0.80:
            return None   # High trust, no nudge needed

        return None

    # ── Serialization ──────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        import json
        data = {
            "profiles": {
                pid: {
                    "expertise": p.expertise,
                    "alpha": p.alpha,
                    "beta": p.beta,
                    "n_interactions": p.n_interactions,
                }
                for pid, p in self._profiles.items()
            }
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: str) -> None:
        import json
        with open(path) as f:
            data = json.load(f)
        for pid, pdata in data["profiles"].items():
            self._profiles[pid] = DeveloperProfile(
                developer_id=pid,
                expertise=pdata["expertise"],
                alpha=pdata["alpha"],
                beta=pdata["beta"],
                n_interactions=pdata["n_interactions"],
            )
        logger.info(f"Loaded {len(self._profiles)} developer profiles")

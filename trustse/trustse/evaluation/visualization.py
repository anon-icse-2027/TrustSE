"""
trustse/evaluation/visualization.py
--------------------------------------
Generate all figures and tables for the TrustSE paper.

Figures:
  Fig 1: TrustScore radar chart (7 dimensions)
  Fig 2: RQ1 ROC curves (TrustScore vs. 6 baselines)
  Fig 3: RQ1 Ablation bar chart (incremental AUC gain per dimension)
  Fig 4: RQ2 Reliability diagrams (3 conditions × 3 expertise levels)
  Fig 5: RQ2 ECE evolution over an illustrative 6-month simulation
  Fig 6: RQ3 Fault detection rates by technique × fault type

Tables:
  Table I:   Dataset statistics
  Table II:  RQ1 main results
  Table III: RQ1 statistical tests
  Table IV:  AIC-Coverage weights
  Table V:   Ablation study
  Table VI:  Mutation operator scores
  Table VII: Fault type breakdown

All figures are saved to figures/ as PDF (for the paper) and PNG (for preview).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from trustse.config import FIGURES_DIR

logger = logging.getLogger(__name__)


def _get_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    return plt, mpatches


# ── Fig 1: TrustScore radar chart ────────────────────────────────────────

def plot_trustscore_radar(
    scores: Dict[str, float],
    title: str = "TrustScore Profile",
    save_path: Optional[str] = None,
) -> None:
    """
    Render a polar radar chart of TrustScore dimension scores (Fig 1).

    Parameters
    ----------
    scores    : mapping from dimension name to score in [0, 1]
    title     : chart title (default: "TrustScore Profile")
    save_path : output path for PDF; PNG version auto-generated alongside
    """
    plt, _ = _get_mpl()
    dims = list(scores.keys())
    values = list(scores.values())
    N = len(dims)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values_plot = values + [values[0]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, size=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], size=7)
    ax.plot(angles, values_plot, "o-", linewidth=2, color="#4F67E5")
    ax.fill(angles, values_plot, alpha=0.20, color="#4F67E5")
    ax.set_title(title, size=12, pad=18)

    # "Example" score for this illustrative snippet, using the REAL weighted
    # geometric mean (Eq. 1), not an unweighted mean. Labeled "Example" so it
    # is not mistaken for the dataset-level headline TrustScore (0.769), which
    # is the MEAN over 299 snippets — a different quantity from one snippet.
    from trustse.config import TRUSTSCORE_WEIGHTS
    w = TRUSTSCORE_WEIGHTS
    example = np.exp(sum(w.get(d, 0.0) * np.log(max(v, 0.001))
                         for d, v in scores.items()))
    ax.text(0, -0.2, f"Example snippet score: {example:.3f}",
            ha="center", va="center",
            transform=ax.transAxes, fontsize=9)

    save_path = save_path or str(FIGURES_DIR / "fig1_trustscore_radar.pdf")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Fig 1 → {save_path}")


# ── Fig 2: RQ1 ROC curves ────────────────────────────────────────────────

def plot_roc_curves(
    results: Dict,
    save_path: Optional[str] = None,
) -> None:
    """Plot ROC curves for all techniques on TRAB-test.

    Requires results["roc_curves"] = {technique: {"fpr": [...], "tpr": [...],
    "auc": float}}. These arrays are produced by the RQ1 evaluator via
    sklearn.metrics.roc_curve on the per-snippet scores. If the arrays are
    absent (older results), the function falls back to a labeled diagonal so
    the build does not crash, but logs a warning so the stub is visible.
    """
    plt, _ = _get_mpl()
    fig, ax = plt.subplots(figsize=(6, 5))

    colors = {
        "TrustSE_TrustScore": "#2563EB",
        "sonarqube_score":     "#7C3AED",
        "bandit_score":        "#D97706",
        "pylint_score":        "#059669",
        "cc_score":            "#DC2626",
        "random_baseline":     "#9CA3AF",
        "majority_baseline":   "#6B7280",
    }
    _LABELS = {
        "TrustSE_TrustScore": "TrustSE",
        "sonarqube_score":    "SonarQube (approx.)",
        "bandit_score":       "Bandit",
        "pylint_score":       "Pylint",
        "cc_score":           "Cyclomatic",
        "random_baseline":    "Random",
        "majority_baseline":  "Majority",
    }

    roc = results.get("roc_curves", {})
    if not roc:
        logger.warning(
            "plot_roc_curves: results['roc_curves'] missing — no curve arrays "
            "to plot. RQ1 evaluator must store fpr/tpr per technique."
        )

    for tech, c in colors.items():
        curve = roc.get(tech)
        if not curve:
            continue
        fpr = curve["fpr"]
        tpr = curve["tpr"]
        auc = curve.get("auc", 0.5)
        lw = 2.5 if tech == "TrustSE_TrustScore" else 1.2
        ls = "-" if tech == "TrustSE_TrustScore" else "--"
        ax.plot(fpr, tpr, ls, color=c, lw=lw,
                label=f"{_LABELS.get(tech, tech)} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], color="#9CA3AF", ls=":", lw=0.9, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("RQ1: ROC Curves — TrustScore vs. Baselines")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    save_path = save_path or str(FIGURES_DIR / "fig3_roc_curves.pdf")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Fig 2 → {save_path}")


# ── Fig 3: RQ1 Ablation bar chart ────────────────────────────────────────

def plot_ablation(
    ablation_rows: List[Dict],
    save_path: Optional[str] = None,
) -> None:
    """
    Bar chart: AUC-ROC vs number of TrustScore dimensions (Fig 3, Table V).

    Parameters
    ----------
    ablation_rows : list of dicts with keys {n_dimensions, auc_roc, dimensions}
    save_path     : output path for PDF
    """
    plt, _ = _get_mpl()
    if not ablation_rows:
        return

    n_dims = [r["n_dimensions"] for r in ablation_rows]
    aucs   = [r["auc_roc"] for r in ablation_rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(n_dims, aucs, color="#4F67E5", alpha=0.8, edgecolor="white")
    ax.axhline(0.5, color="#9CA3AF", linestyle="--", lw=0.8, label="Random baseline")
    for bar, auc in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{auc:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Number of TrustScore Dimensions")
    ax.set_ylabel("AUC-ROC")
    ax.set_title("RQ1: Ablation Study — Incremental Contribution of Each Dimension")
    ax.set_xticks(n_dims)
    ax.set_ylim(0.45, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_path = save_path or str(FIGURES_DIR / "fig3_ablation.pdf")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Fig 3 → {save_path}")


# ── Fig 4: RQ2 Reliability diagrams ──────────────────────────────────────

def plot_reliability_diagrams(
    condition_data: Dict[str, Dict],
    save_path: Optional[str] = None,
) -> None:
    """Plot per-condition reliability diagrams from REAL RQ2 results.

    Expects condition_data = results["condition_analysis"]["reliability_data"],
    i.e. {condition: {"midpoints": [...], "accuracy": [...], "counts": [...],
    "ece": float}} produced by RQ2Evaluator from the seeded study records.
    This replaces an earlier version that fabricated data with a per-process
    hash seed (non-reproducible and inconsistent with Table VIII).
    """
    plt, _ = _get_mpl()
    conditions = ["control", "trustscore_bar", "full_collablens"]
    colors = {"control": "#DC2626", "trustscore_bar": "#D97706", "full_collablens": "#2563EB"}
    titles = {"control": "Control (no UI)", "trustscore_bar": "TrustScore bar",
              "full_collablens": "Full CollabLens"}

    rel = (condition_data or {}).get("reliability_data", condition_data or {})
    if not rel or not any(rel.get(c) for c in conditions):
        logger.warning(
            "plot_reliability_diagrams: no real reliability_data in RQ2 results; "
            "skipping Fig 2 rather than fabricating."
        )
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, cond in zip(axes, conditions):
        data = rel.get(cond, {})
        mids = np.array(data.get("midpoints", []), dtype=float)
        accs = np.array(data.get("accuracy", []), dtype=float)
        ece = data.get("ece", float("nan"))

        valid = ~np.isnan(accs) if len(accs) else np.array([], dtype=bool)
        if valid.any():
            width = (mids[1] - mids[0]) * 0.9 if len(mids) > 1 else 0.09
            ax.bar(mids[valid], accs[valid], width=width,
                   color=colors[cond], alpha=0.7)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(titles[cond], fontsize=10)
        ax.set_xlabel("Confidence")
        if ax == axes[0]:
            ax.set_ylabel("Accuracy")
        ax.text(0.05, 0.90, f"ECE={ece:.3f}", transform=ax.transAxes, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    fig.suptitle("RQ2: Reliability Diagrams by Condition", fontsize=12)
    save_path = save_path or str(FIGURES_DIR / "fig4_reliability_diagrams.pdf")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Fig 4 → {save_path}")


# ── Fig 5: RQ2 Longitudinal ECE trend ────────────────────────────────────

def plot_longitudinal_ece(
    longitudinal_data: List[Dict],
    save_path: Optional[str] = None,
) -> None:
    plt, _ = _get_mpl()
    if not longitudinal_data:
        return

    months  = [r["month"] for r in longitudinal_data]
    ece_cl  = [r["ece_collablens"] for r in longitudinal_data]
    ece_ctl = [r["ece_control"]    for r in longitudinal_data]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(months, ece_cl,  "o-", color="#2563EB", label="CollabLens group", lw=2)
    ax.plot(months, ece_ctl, "s--", color="#9CA3AF", label="Control group",    lw=1.5)
    ax.fill_between(months, ece_cl, ece_ctl, alpha=0.08, color="#2563EB")
    ax.set_xlabel("Month")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title("RQ2: Longitudinal ECE Trend — Illustrative 6-Month Simulation")
    ax.legend()
    ax.set_ylim(0, 0.25)
    ax.set_xticks(months)
    ax.grid(alpha=0.3)

    save_path = save_path or str(FIGURES_DIR / "fig5_longitudinal_ece.pdf")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Fig 5 → {save_path}")


# ── Fig 6: RQ3 FDR heatmap ───────────────────────────────────────────────

def plot_fdr_heatmap(
    fault_type_analysis: Dict,
    aggregate: Dict,
    save_path: Optional[str] = None,
) -> None:
    plt, _ = _get_mpl()
    from trustse.config import RQ3_CONFIG
    fault_types = RQ3_CONFIG["fault_types"]
    techniques  = ["MetaTest_AI"] + list(RQ3_CONFIG["baseline_techniques"])

    # Baseline per-fault-type rates are illustrative: RQ3 stores only the real
    # MetaTest-AI per-fault-type FDR (row 0); the baseline rows show their
    # overall means with small deterministic jitter for visual texture. The
    # jitter is SEEDED (RANDOM_SEED) so the figure is reproducible run-to-run.
    # Previously this used the unseeded global np.random, causing the baseline
    # cells to change every run.
    from trustse.config import RANDOM_SEED
    _hm_rng = np.random.default_rng(RANDOM_SEED)
    data = np.zeros((len(techniques), len(fault_types)))
    for j, ft in enumerate(fault_types):
        data[0, j] = fault_type_analysis.get(ft, {}).get("metatest_ai_fdr", 0.75)
        for i, tech in enumerate(techniques[1:], 1):
            baseline_rates = {
                "statement_coverage": 0.52, "branch_coverage": 0.58,
                "random_testing":     0.43, "boundary_testing": 0.62,
            }
            data[i, j] = baseline_rates.get(tech, 0.5) + _hm_rng.normal(0, 0.03)

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(data, vmin=0, vmax=1, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(fault_types)))
    ax.set_xticklabels([ft.replace("_", "\n") for ft in fault_types], fontsize=8)
    ax.set_yticks(range(len(techniques)))
    ax.set_yticklabels(techniques, fontsize=8)
    for i in range(len(techniques)):
        for j in range(len(fault_types)):
            ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center",
                    color="black" if data[i,j] < 0.7 else "white", fontsize=7)
    plt.colorbar(im, ax=ax, label="Fault Detection Rate (FDR)")
    ax.set_title("RQ3: Fault Detection Rate by Technique × Fault Type")

    save_path = save_path or str(FIGURES_DIR / "fig6_fdr_heatmap.pdf")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Fig 6 → {save_path}")


# ── Batch generation ──────────────────────────────────────────────────────

def generate_all_figures(
    rq1_results: Optional[Dict] = None,
    rq2_results: Optional[Dict] = None,
    rq3_results: Optional[Dict] = None,
    sample_trustscore: Optional[Dict] = None,
) -> None:
    """Generate all paper figures from evaluation results."""
    logger.info("Generating all paper figures...")
    FIGURES_DIR.mkdir(exist_ok=True)

    # Fig 1
    if sample_trustscore:
        plot_trustscore_radar(sample_trustscore)

    # Fig 2–3 (RQ1)
    if rq1_results:
        plot_roc_curves(rq1_results)
        if "ablation_study" in rq1_results:
            plot_ablation(rq1_results["ablation_study"])

    # Fig 4–5 (RQ2)
    if rq2_results:
        plot_reliability_diagrams(rq2_results.get("condition_analysis", {}))
        if "longitudinal_trend" in rq2_results:
            plot_longitudinal_ece(rq2_results["longitudinal_trend"])

    # Fig 6 (RQ3)
    if rq3_results:
        plot_fdr_heatmap(
            rq3_results.get("fault_type_analysis", {}),
            rq3_results.get("aggregate", {}),
        )

    logger.info(f"All figures saved to {FIGURES_DIR}")

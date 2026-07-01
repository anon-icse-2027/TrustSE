"""
trustse/evaluation/rq1_eval.py
---------------------------------
RQ1 Evaluation: Can TrustScore accurately predict downstream defect rates?

Experimental protocol (Section 5.1, TrustSE paper):
  1. Load TRAB-test split (held-out, never seen during weight calibration)
  2. Score each snippet with TrustScore and with 6 baseline techniques
  3. Compute prediction metrics: AUC-ROC, F1, MCC, AP, Brier score
  4. Statistical tests: Wilcoxon vs. each baseline (BH-corrected)
  5. Ablation: incrementally add dimensions and report AUC change
  6. Domain analysis: performance across 5 programming languages

All output is written to results/rq1/ as JSON + CSV for reproducibility.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import click
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold

from trustse.config import (
    RQ1_CONFIG, EVAL_CONFIG, TRUSTSCORE_WEIGHTS, RANDOM_SEED, RESULTS_DIR
)
from trustse.trustscore.scorer import TrustScorer, TrustScoreResult
from trustse.evaluation.statistical_tests import (
    StatisticalAnalyzer, cliffs_delta, effect_magnitude_cliffs
)

logger = logging.getLogger(__name__)

RQ1_RESULTS_DIR = RESULTS_DIR / "rq1"
RQ1_RESULTS_DIR.mkdir(exist_ok=True)


@dataclass
class SnippetRecord:
    """A single TRAB dataset record for RQ1 evaluation."""
    snippet_id: str
    code: str
    has_defect: bool
    language: str = "python"
    intent: Optional[str] = None
    defect_type: Optional[str] = None
    repo: Optional[str] = None
    trustscore: Optional[float] = None
    dimensions: Dict[str, float] = field(default_factory=dict)
    # Accept extra TRAB schema fields without failing
    commit_hash: Optional[str] = None
    ai_generated: bool = True
    ai_tool: Optional[str] = None
    test_failures: int = 0
    reviewer_agreement: float = 1.0
    split: str = "test"


@dataclass
class TechniqueResult:
    """Evaluation result for a single scoring technique."""
    technique: str
    n_snippets: int
    auc_roc: float
    f1: float
    mcc: float
    average_precision: float
    brier_score: float
    threshold_f1: float      # Optimal classification threshold (by F1)
    predictions: np.ndarray = field(default_factory=lambda: np.array([]))
    labels: np.ndarray = field(default_factory=lambda: np.array([]))

    def to_dict(self) -> Dict:
        return {
            "technique": self.technique,
            "n_snippets": self.n_snippets,
            "auc_roc":   round(self.auc_roc, 4),
            "f1":        round(self.f1, 4),
            "mcc":       round(self.mcc, 4),
            "ap":        round(self.average_precision, 4),
            "brier":     round(self.brier_score, 4),
        }


class RQ1Evaluator:
    """
    Runs the full RQ1 experiment.

    Parameters
    ----------
    data_path : str
        Path to the TRAB-test split (JSON file with list of SnippetRecords).
    baselines_dir : str
        Directory containing pre-computed baseline scores as CSV files.
    use_embeddings : bool
        Whether to use CodeBERT for semantic scoring (slower but more accurate).
    """

    BASELINES = [
        "sonarqube_score",
        "bandit_score",
        "pylint_score",
        "cc_score",          # Cyclomatic complexity only
        "random_baseline",
        "majority_baseline", # Always predict majority class
    ]

    def __init__(
        self,
        data_path: str,
        baselines_path: Optional[str] = None,
        use_embeddings: bool = False,
        behavioral_mode: str = "edge_inputs",
    ):
        self.scorer = TrustScorer(
            use_embeddings=use_embeddings,
            behavioral_mode=behavioral_mode,
        )
        self._behavioral_mode = behavioral_mode
        self.stat = StatisticalAnalyzer()
        self.data_path = data_path
        self.baselines_path = baselines_path
        self._records: List[SnippetRecord] = []
        self._baseline_scores: Dict[str, np.ndarray] = {}

    def run(self, save_results: bool = True) -> Dict:
        """Execute the full RQ1 evaluation pipeline."""
        logger.info("RQ1 evaluation started")
        t0 = time.perf_counter()

        # 1. Load data
        self._load_data()
        logger.info(f"Loaded {len(self._records)} snippets from TRAB-test")

        # 2. Score with TrustScore
        logger.info("Scoring snippets with TrustScore...")
        ts_scores = self._score_with_trustscore()

        # 3. Load/generate baseline scores
        self._load_or_generate_baselines(ts_scores)

        # 4. Compute metrics for each technique
        labels = np.array([r.has_defect for r in self._records], dtype=int)
        technique_results: Dict[str, TechniqueResult] = {}

        for technique, scores in {
            "TrustSE_TrustScore": ts_scores, **self._baseline_scores
        }.items():
            tr = self._compute_metrics(technique, scores, labels)
            technique_results[technique] = tr
            logger.info(f"  {technique}: AUC={tr.auc_roc:.3f} F1={tr.f1:.3f} MCC={tr.mcc:.3f}")

        # 4b. ROC curve arrays (fpr/tpr) for Fig 2 — computed with the SAME
        # orientation used for AUC in _compute_metrics, so the plotted curve
        # and the reported AUC are guaranteed consistent.
        roc_curves: Dict[str, Dict] = {}
        if len(np.unique(labels)) > 1:
            for technique, scores in {
                "TrustSE_TrustScore": ts_scores, **self._baseline_scores
            }.items():
                defect_scores = (1.0 - scores) if "TrustScore" in technique else scores
                defect_scores = np.clip(defect_scores, 0, 1)
                fpr, tpr, _ = roc_curve(labels, defect_scores)
                roc_curves[technique] = {
                    "fpr": [float(x) for x in fpr],
                    "tpr": [float(x) for x in tpr],
                    "auc": float(technique_results[technique].auc_roc),
                }

        # 5. Statistical tests (TrustScore vs. each baseline)
        stat_results = self._run_statistical_tests(
            ts_scores, labels, technique_results
        )

        # 6. Ablation study
        ablation = self._run_ablation(labels)
        leave_one_out  = self._run_leave_one_out(labels) 

        # 7. Language breakdown
        lang_breakdown = self._language_breakdown(ts_scores, labels)

        # 8. Threshold sensitivity analysis
        threshold_analysis = self._threshold_sensitivity(ts_scores, labels)

        elapsed = time.perf_counter() - t0
        summary = {
            "rq1_summary": {
                "n_snippets": len(self._records),
                "defect_rate": float(labels.mean()),
                "elapsed_seconds": round(elapsed, 1),
            },
            "technique_results": {k: v.to_dict() for k, v in technique_results.items()},
            "roc_curves": roc_curves,
            "statistical_tests": stat_results,
            "ablation_study": ablation,
            "leave_one_out":  leave_one_out,
            "language_breakdown": lang_breakdown,
            "threshold_sensitivity": threshold_analysis,
        }

        if save_results:
            self._save_results(summary)

        logger.info(f"RQ1 evaluation complete in {elapsed:.1f}s")
        return summary

    # ── Data loading ───────────────────────────────────────────────────────

    def _load_data(self) -> None:
        with open(self.data_path) as f:
            data = json.load(f)

        # TRABDataset.save() writes {"metadata": {...}, "snippets": [...]}
        # The synthetic generator writes a bare list.
        # Handle both.
        if isinstance(data, list):
            raw = data
        elif isinstance(data, dict) and "snippets" in data:
            raw = data["snippets"]
        else:
            raise ValueError(
                f"Unrecognised JSON format in {self.data_path}. "
                f"Expected a list or {{metadata, snippets}} dict."
            )

        self._records = [SnippetRecord(**r) for r in raw]
        if len(self._records) < 50:
            raise ValueError(f"Too few records ({len(self._records)}); need ≥ 50")

    # ── TrustScore scoring ────────────────────────────────────────────────

    def _score_with_trustscore(self) -> np.ndarray:
        scores = []
        for rec in self._records:
            try:
                result = self.scorer.score(rec.code, intent=rec.intent, language=rec.language)
                rec.trustscore = result.overall_score
                rec.dimensions = result.dimensions
            except Exception as e:
                logger.warning(f"Scoring failed for {rec.snippet_id}: {e}")
                rec.trustscore = 0.5
            scores.append(rec.trustscore)
        return np.array(scores, dtype=float)

    # ── Baselines ──────────────────────────────────────────────────────────

    def _load_or_generate_baselines(self, ts_scores: np.ndarray) -> None:
        """Load pre-computed baseline scores or generate synthetic ones for testing."""
        if self.baselines_path and Path(self.baselines_path).exists():
            df = pd.read_csv(self.baselines_path)
            for col in self.BASELINES:
                if col in df.columns:
                    self._baseline_scores[col] = df[col].values
        else:
            raise FileNotFoundError(
                "No real baselines available. Pass --baselines pointing to the CSV "
                "produced by scripts/run_real_baselines.py (run that first). Synthetic "
                "baseline generation has been removed: the paper's anti-prediction "
                "result must come from real Bandit/Pylint/Radon runs, not simulated "
                f"scores. Expected file: {self.baselines_path or 'results/rq1/baselines.csv'}"
            )

    # ── Metrics ───────────────────────────────────────────────────────────

    def _compute_metrics(
        self, technique: str, scores: np.ndarray, labels: np.ndarray
    ) -> TechniqueResult:
        # For techniques that produce risk scores (higher = defect),
        # we invert TrustScore (higher TrustScore = less defect risk)
        defect_scores = 1.0 - scores if "TrustScore" in technique else scores
        defect_scores = np.clip(defect_scores, 0, 1)

        auc = roc_auc_score(labels, defect_scores) if len(np.unique(labels)) > 1 else 0.5
        ap = average_precision_score(labels, defect_scores) if labels.sum() > 0 else 0.0
        brier = brier_score_loss(labels, defect_scores)

        # Find threshold maximising F1
        precisions, recalls, thresholds = precision_recall_curve(labels, defect_scores)
        f1_scores_per_t = (
            2 * precisions * recalls / (precisions + recalls + 1e-8)
        )
        best_idx = np.argmax(f1_scores_per_t)
        best_threshold = float(thresholds[best_idx]) if len(thresholds) > best_idx else 0.5

        preds = (defect_scores >= best_threshold).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        mcc = matthews_corrcoef(labels, preds)

        return TechniqueResult(
            technique=technique,
            n_snippets=len(scores),
            auc_roc=float(auc),
            f1=float(f1),
            mcc=float(mcc),
            average_precision=float(ap),
            brier_score=float(brier),
            threshold_f1=best_threshold,
            predictions=preds,
            labels=labels,
        )

    # ── Statistical tests ──────────────────────────────────────────────────

    def _run_statistical_tests(
        self,
        ts_scores: np.ndarray,
        labels: np.ndarray,
        technique_results: Dict[str, TechniqueResult],
    ) -> List[Dict]:
        """
        Compare AUC(TrustScore) vs AUC(each baseline) with DeLong's test for
        correlated ROC curves (the correct test for comparing AUCs on the
        same samples; reviewer objection #7). Uses raw continuous scores
        oriented as defect-likelihood, matching how AUC is computed in
        _compute_metrics, NOT thresholded predictions. The prior Wilcoxon-
        on-thresholded-predictions test produced identical, meaningless
        p-values across baselines that degenerate to a near-constant
        prediction at their selected threshold (several TRAB baselines have
        MCC=0, i.e. F1 == the "always predict the majority class" value at
        this benchmark's 67.2% defect prevalence) — DeLong avoids this by
        never thresholding. BH-corrected across the baseline family.
        """
        import sys, os
        _scripts = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "scripts")
        if _scripts not in sys.path:
            sys.path.insert(0, _scripts)
        from delong_test import delong_roc_test, bh_correct

        # Orient every score as defect-likelihood (higher = more likely
        # defect), identical to the orientation used for AUC/ROC above.
        ts_defect = np.clip(1.0 - ts_scores, 0, 1)

        names, pvals, deltas, aucs_ts, aucs_bl = [], [], [], [], []
        for name, raw in self._baseline_scores.items():
            baseline_defect = np.clip(np.asarray(raw, dtype=float), 0, 1)
            if len(baseline_defect) != len(ts_defect):
                continue
            p, auc_ts, auc_bl = delong_roc_test(labels, ts_defect, baseline_defect)
            names.append(name)
            pvals.append(p)
            aucs_ts.append(auc_ts)
            aucs_bl.append(auc_bl)
            deltas.append(auc_ts - auc_bl)

        adj = bh_correct(pvals) if pvals else []

        def _magnitude(d: float) -> str:
            ad = abs(d)
            if ad >= 0.20:
                return "large"
            if ad >= 0.10:
                return "medium"
            if ad >= 0.05:
                return "small"
            return "negligible"

        results = []
        for i, name in enumerate(names):
            p_raw, p_adj = pvals[i], adj[i]
            results.append({
                "test": f"DeLong: TrustScore vs {name}",
                # Full precision preserved -- do NOT round(p, 4): with n~265
                # and a real effect, DeLong p-values are often far below
                # 1e-4, and rounding to 4 d.p. collapses every such value to
                # the SAME displayed "0.0000", which looks identical to the
                # Wilcoxon degenerate-prediction bug this test exists to fix
                # even though the underlying p-values are genuinely distinct.
                "p_value": float(p_raw),
                "p_corrected": float(p_adj),
                "p_value_display": f"{p_raw:.2e}" if p_raw < 1e-4 else f"{p_raw:.4f}",
                "p_corrected_display": f"{p_adj:.2e}" if p_adj < 1e-4 else f"{p_adj:.4f}",
                "significant_corrected": bool(p_adj < 0.05),
                "effect_size": round(deltas[i], 4),
                "effect_magnitude": _magnitude(deltas[i]),
                "auc_trustscore": round(aucs_ts[i], 4),
                "auc_baseline": round(aucs_bl[i], 4),
                "auc_difference": round(deltas[i], 4),
            })
        return results

    # ── Ablation study ─────────────────────────────────────────────────────
    
    def _subset_geomean(self, rec: SnippetRecord, dims: List[str]) -> float:
        """
        Renormalized weighted geometric mean over a dimension subset, using the
        DEPLOYED scorer's epsilon. At the full 7-D subset (total_w == 1.0) this
        equals TrustScorer._weighted_geometric_mean exactly, so any 7-D ablation
        reproduces the headline. Single source of truth for both the cumulative
        ablation and the leave-one-out below.
        """
        if not rec.dimensions:
            return 0.5
        total_w = sum(TRUSTSCORE_WEIGHTS.get(d, 0) for d in dims)
        if total_w == 0:
            return 0.5
        epsilon = self.scorer._epsilon
        log_score = sum(
            TRUSTSCORE_WEIGHTS.get(d, 0) * np.log(max(rec.dimensions.get(d, 0.5), epsilon))
            for d in dims
        ) / total_w
        return float(np.exp(log_score))

    def _run_ablation(self, labels: np.ndarray) -> List[Dict]:
        """Cumulative ablation (renders as Table II). Routes through
        _subset_geomean so the 7-D row reproduces the headline by construction."""
        results = []
        for dims in RQ1_CONFIG["ablation_combinations"]:
            scores = np.array([self._subset_geomean(rec, dims) for rec in self._records])
            auc = roc_auc_score(labels, 1.0 - scores) if len(np.unique(labels)) > 1 else 0.5
            results.append({
                "dimensions": dims,
                "n_dimensions": len(dims),
                "auc_roc": round(float(auc), 4),
            })
        return results

    def _run_leave_one_out(self, labels: np.ndarray) -> Dict:
        """
        Order-independent leave-one-out ablation (§IV-A4 prose). Removes each
        dimension from the full seven and measures the AUC change, via the same
        _subset_geomean the cumulative ablation and deployed scorer use.

            delta = AUC(without dim) - AUC(full);  delta < 0  =>  dimension contributes.

        full_auc is computed from the full 7-D subset, so it equals the headline
        and every delta is internally consistent.
        """
        all_dims = list(TRUSTSCORE_WEIGHTS.keys())

        def _auc(subset: List[str]) -> float:
            scores = np.array([self._subset_geomean(rec, subset) for rec in self._records])
            return roc_auc_score(labels, 1.0 - scores) if len(np.unique(labels)) > 1 else 0.5

        full_auc = _auc(all_dims)                               # == headline
        per_dim = []
        for drop in all_dims:
            auc_wo = _auc([d for d in all_dims if d != drop])
            per_dim.append({
                "removed": drop,
                "auc_without": round(float(auc_wo), 4),
                "delta_auc": round(float(auc_wo - full_auc), 4),   # < 0  => contributes
                "contributes": bool(auc_wo < full_auc),
            })
        per_dim.sort(key=lambda r: r["delta_auc"])              # strongest contributor first
        return {
            "full_auc": round(float(full_auc), 4),
            "per_dimension": per_dim,
            "contributing": [r["removed"] for r in per_dim if r["contributes"]],
            "non_contributing": [r["removed"] for r in per_dim if not r["contributes"]],
        }

    # ── Language breakdown ────────────────────────────────────────────────

    def _language_breakdown(
        self, ts_scores: np.ndarray, labels: np.ndarray
    ) -> Dict[str, Dict]:
        from collections import defaultdict
        by_lang: Dict[str, Tuple[List[float], List[int]]] = defaultdict(lambda: ([], []))
        for rec, score in zip(self._records, ts_scores):
            lang = rec.language or "unknown"
            by_lang[lang][0].append(score)
            by_lang[lang][1].append(int(rec.has_defect))

        result = {}
        for lang, (scores, lbs) in by_lang.items():
            s, lb = np.array(scores), np.array(lbs)
            if len(s) >= 10 and len(np.unique(lb)) > 1:
                auc = roc_auc_score(lb, 1.0 - s)
            else:
                auc = float("nan")
            result[lang] = {
                "n": len(s),
                "defect_rate": float(lb.mean()) if len(lb) > 0 else 0.0,
                "auc_roc": round(float(auc), 4),
                "mean_trustscore": round(float(s.mean()), 4),
            }
        return result

    # ── Threshold sensitivity ──────────────────────────────────────────────

    def _threshold_sensitivity(
        self, ts_scores: np.ndarray, labels: np.ndarray
    ) -> List[Dict]:
        """
        Compute F1, MCC, precision, recall at each operating threshold.

        TrustScore is a quality score: lower values predict defects.
        Therefore: predict_defect = (trustscore < threshold).

        Note: AUC-ROC is computed with negated scores and is unaffected
        by this threshold convention; the threshold table uses the
        correct direction for binary classification.
        """
        rows = []
        for thresh in np.arange(0.3, 0.9, 0.05):
            # CORRECT direction: predict defect when TrustScore is LOW
            preds = (ts_scores < thresh).astype(int)
            f1   = f1_score(labels, preds, zero_division=0)
            mcc  = matthews_corrcoef(labels, preds)
            tp   = float(np.sum((preds == 1) & (labels == 1)))
            prec = tp / max(1, float(preds.sum()))
            rec  = tp / max(1, float(labels.sum()))
            rows.append({
                "threshold":  round(float(thresh), 2),
                "f1":         round(float(f1),   4),
                "mcc":        round(float(mcc),  4),
                "precision":  round(prec,         4),
                "recall":     round(rec,           4),
            })
        return rows

    # ── Persistence ───────────────────────────────────────────────────────

    def _save_results(self, summary: Dict) -> None:
        ts = int(time.time())
        path = RQ1_RESULTS_DIR / f"rq1_results_{ts}.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        # Also save a CSV of per-snippet scores for reproducibility
        rows = []
        for rec in self._records:
            row = {
                "snippet_id": rec.snippet_id,
                "language": rec.language,
                "has_defect": int(rec.has_defect),
                "trustscore": rec.trustscore,
            }
            row.update({f"dim_{k}": v for k, v in (rec.dimensions or {}).items()})
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            RQ1_RESULTS_DIR / f"per_snippet_{ts}.csv", index=False
        )
        logger.info(f"Results saved to {RQ1_RESULTS_DIR}")


# ── Helpers ───────────────────────────────────────────────────────────────



# ── CLI ───────────────────────────────────────────────────────────────────

@click.command()
@click.argument("data_path", type=click.Path(exists=True))
@click.option("--baselines", "-b", default=None, help="CSV with pre-computed baseline scores")
@click.option("--embeddings", is_flag=True, help="Use CodeBERT for semantic scoring")
@click.option("--no-save", is_flag=True, help="Skip saving results to disk")
def cli_eval(data_path: str, baselines: str, embeddings: bool, no_save: bool):
    """Run RQ1 evaluation on TRAB-test split."""
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ev = RQ1Evaluator(data_path, baselines_path=baselines, use_embeddings=embeddings)
    results = ev.run(save_results=not no_save)

    from rich.console import Console
    from rich.table import Table
    console = Console()
    table = Table(title="RQ1 Results — TrustScore vs Baselines")
    table.add_column("Technique")
    table.add_column("AUC-ROC", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("MCC", justify="right")
    for name, r in results["technique_results"].items():
        style = "bold green" if name.startswith("TrustSE") else ""
        table.add_row(name, f"{r['auc_roc']:.3f}", f"{r['f1']:.3f}", f"{r['mcc']:.3f}",
                      style=style)
    console.print(table)

    console.print("\n[bold]Ablation study (AUC-ROC by dimension subset):[/bold]")
    for row in results["ablation_study"]:
        dims_str = " + ".join(row["dimensions"])
        console.print(f"  [{row['n_dimensions']}D] {dims_str}: AUC={row['auc_roc']:.3f}")


if __name__ == "__main__":
    cli_eval()

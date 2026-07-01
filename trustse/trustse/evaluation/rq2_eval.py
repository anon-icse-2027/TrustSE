"""
trustse/evaluation/rq2_eval.py
---------------------------------
RQ2 Evaluation: How do developer trust dynamics evolve, and what UI designs
produce calibrated trust without impairing productivity?

RQ2 is a SIMULATION-BASED PILOT (Section 5.2, TrustSE paper). All participants
and interactions are synthetic, generated from a parameterized trust-dynamics
model with a fixed seed; there is no human-subjects data here. A preregistered
human-subjects study is future work.

Simulated protocol mirrored by the model:
  - 60 SIMULATED participants × 3 expertise levels
  - 8 coding tasks per session, each with an AI suggestion to evaluate
  - 3 conditions: No UI (control), TrustScore bar only, Full CollabLens nudges
  - Measured: ECE, task accuracy, time-on-task, acceptance rate
  - Illustrative longitudinal trajectory (parameterized learning-curve model;
    NOT a field study and NOT from logged interactions)

This module provides:
  - SessionRecord and StudyRecord data classes
  - Per-condition calibration metric computation
  - Mixed-effects model approximation for expertise × condition
  - Illustrative monthly ECE trend (simulation)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from trustse.config import RQ2_CONFIG, EVAL_CONFIG, RESULTS_DIR, RANDOM_SEED
from trustse.calibration.trust_model import TrustCalibrationModel, Interaction
from trustse.evaluation.statistical_tests import StatisticalAnalyzer

logger = logging.getLogger(__name__)
RQ2_RESULTS_DIR = RESULTS_DIR / "rq2"
RQ2_RESULTS_DIR.mkdir(exist_ok=True)

EXPERTISE_LEVELS = RQ2_CONFIG["expertise_levels"]
CONDITIONS = ["control", "trustscore_bar", "full_collablens"]


@dataclass
class TaskRecord:
    """One developer completing one coding task."""
    participant_id: str
    task_id: str
    session_id: str
    condition: str             # control | trustscore_bar | full_collablens
    expertise: str             # novice | intermediate | expert
    trustscore: float          # Score shown (if condition != control)
    stated_trust: float        # Developer's trust rating (Likert → [0,1])
    accepted: bool
    task_correct: bool         # Was the final submission correct?
    time_seconds: float
    intervention_shown: bool   # Was a nudge shown?
    post_nudge_changed: bool   # Did the developer change decision after nudge?


@dataclass
class ParticipantSummary:
    participant_id: str
    expertise: str
    condition: str
    ece: float
    ace: float          # equal-mass-bin variant (Kumar NeurIPS'19)
    mce: float
    mean_stated_trust: float
    mean_actual_accuracy: float
    n_tasks: int
    acceptance_rate: float
    mean_time_seconds: float
    n_interventions: int
    n_decisions_changed: float


class RQ2Evaluator:
    """
    Evaluates RQ2: developer trust calibration across conditions.
    """

    def __init__(self, data_path: Optional[str] = None):
        self.model = TrustCalibrationModel()
        self.stat = StatisticalAnalyzer()
        self.data_path = data_path
        self._records: List[TaskRecord] = []

    def run(
        self,
        save_results: bool = True,
        synthetic: bool = False,
    ) -> Dict:
        """
        Execute the full RQ2 analysis.

        Parameters
        ----------
        synthetic : bool
            If True, generate synthetic data matching the study protocol
            (for testing / demo purposes).
        """
        logger.info("RQ2 evaluation started")
        t0 = time.perf_counter()

        if synthetic or not self.data_path:
            self._records = self._generate_synthetic_study()
        else:
            self._records = self._load_study_data()

        # Per-participant calibration
        summaries = self._compute_participant_summaries()

        # Between-condition analysis
        condition_analysis = self._between_condition_analysis(summaries)

        # Expertise × condition interaction
        interaction_analysis = self._expertise_condition_interaction(summaries)

        # Longitudinal trend (illustrative 6-month simulation, not a field study)
        longitudinal = self._longitudinal_analysis()

        elapsed = time.perf_counter() - t0
        results = {
            "rq2_summary": {
                "n_participants": len(set(r.participant_id for r in self._records)),
                "n_tasks_total": len(self._records),
                "conditions": CONDITIONS,
                "elapsed_seconds": round(elapsed, 1),
            },
            "participant_summaries": [asdict(s) for s in summaries],
            "condition_analysis": condition_analysis,
            "expertise_condition_interaction": interaction_analysis,
            "longitudinal_trend": longitudinal,
        }

        if save_results:
            ts = int(time.time())
            path = RQ2_RESULTS_DIR / f"rq2_results_{ts}.json"
            with open(path, "w") as f:
                json.dump(results, f, indent=2, default=str)
            logger.info(f"Saved RQ2 results to {path}")

        logger.info(f"RQ2 evaluation complete in {elapsed:.1f}s")
        return results

    # ── Participant summaries ──────────────────────────────────────────────

    def _compute_participant_summaries(self) -> List[ParticipantSummary]:
        from collections import defaultdict
        by_participant: Dict[str, List[TaskRecord]] = defaultdict(list)
        for rec in self._records:
            by_participant[rec.participant_id].append(rec)

        summaries = []
        for pid, tasks in by_participant.items():
            confs = np.array([t.stated_trust for t in tasks])
            corrects = np.array([float(t.task_correct) for t in tasks])

            # ECE using calibration model
            synthetic_interactions = [
                Interaction(
                    session_id=t.session_id, task_id=t.task_id,
                    code_hash="", trustscore=t.trustscore,
                    developer_trust=t.stated_trust, accepted=t.accepted,
                    defect_introduced=not t.task_correct,
                )
                for t in tasks
            ]
            cal_metrics = self.model.compute_ece(synthetic_interactions)

            summaries.append(ParticipantSummary(
                participant_id=pid,
                expertise=tasks[0].expertise,
                condition=tasks[0].condition,
                ece=float(cal_metrics.get("ece", float("nan"))),
                ace=float(cal_metrics.get("ace", float("nan"))),
                mce=float(cal_metrics.get("mce", float("nan"))),
                mean_stated_trust=float(confs.mean()),
                mean_actual_accuracy=float(corrects.mean()),
                n_tasks=len(tasks),
                acceptance_rate=float(np.mean([t.accepted for t in tasks])),
                mean_time_seconds=float(np.mean([t.time_seconds for t in tasks])),
                n_interventions=sum(t.intervention_shown for t in tasks),
                n_decisions_changed=float(
                    sum(t.post_nudge_changed for t in tasks if t.intervention_shown)
                ),
            ))
        return summaries

    # ── Between-condition analysis ─────────────────────────────────────────

    def _between_condition_analysis(
        self, summaries: List[ParticipantSummary]
    ) -> Dict:
        results = {}
        metrics = ["ece", "ace", "mean_stated_trust", "acceptance_rate", "mean_time_seconds"]

        # ── Pooled condition-level ECE ────────────────────────────────────
        # Per-participant ECE is unreliable when each participant has few tasks
        # (n=8 tasks → 2 adaptive bins → high-variance estimates).
        # Pooled ECE uses all participants' interactions in a condition together
        # (60 participants × 8 tasks = 480 observations → 10 bins of ~48 each),
        # matching the values displayed in the reliability diagrams (Fig 4).
        pooled_ece: Dict[str, float] = {}
        pooled_ace: Dict[str, float] = {}
        reliability_data: Dict[str, Dict] = {}
        if self._records:
            from collections import defaultdict
            from trustse.calibration.trust_model import Interaction as CalibInteraction

            by_condition: dict = defaultdict(list)
            for rec in self._records:
                by_condition[rec.condition].append(rec)

            for cond, recs in by_condition.items():
                ints = [
                    CalibInteraction(
                        session_id=r.session_id, task_id=r.task_id, code_hash="",
                        trustscore=r.trustscore, developer_trust=r.stated_trust,
                        accepted=r.accepted,
                        defect_introduced=not r.task_correct if r.task_correct is not None else None,
                    )
                    for r in recs
                ]
                metrics_cal = self.model.compute_ece(ints)
                pooled_ece[cond] = float(metrics_cal.get("ece", float("nan")))
                pooled_ace[cond] = float(metrics_cal.get("ace", float("nan")))
                # Real reliability-diagram data for Fig 2 (replaces the old
                # fabricated version). Keyed by condition; consumed by
                # visualization.plot_reliability_diagrams.
                rel = self.model.compute_reliability_diagram(ints)
                rel["ece"] = pooled_ece[cond]
                reliability_data[cond] = rel

        for metric in metrics:
            groups = {
                cond: np.array([
                    getattr(s, metric)
                    for s in summaries
                    if s.condition == cond and not np.isnan(getattr(s, metric, 0))
                ])
                for cond in CONDITIONS
            }

            desc = {c: self.stat.describe(v) for c, v in groups.items() if len(v) > 0}

            # For ECE/ACE: also expose the pooled (condition-level) estimate
            if metric == "ece" and pooled_ece:
                for cond, d in desc.items():
                    if isinstance(d, dict):
                        d["pooled_ece"] = round(pooled_ece.get(cond, float("nan")), 4)
            if metric == "ace" and pooled_ace:
                for cond, d in desc.items():
                    if isinstance(d, dict):
                        d["pooled_ace"] = round(pooled_ace.get(cond, float("nan")), 4)

            # Kruskal-Wallis (non-parametric ANOVA)
            valid_groups = [v for v in groups.values() if len(v) >= 3]
            if len(valid_groups) >= 2:
                from scipy.stats import kruskal
                stat_val, p = kruskal(*valid_groups)
            else:
                stat_val, p = 0.0, 1.0

            # Pairwise: control vs. full_collablens (primary comparison)
            ctrl = groups.get("control", np.array([]))
            full = groups.get("full_collablens", np.array([]))
            if len(ctrl) >= 3 and len(full) >= 3:
                mw = self.stat.mann_whitney_test(ctrl, full)
                pairwise = mw.to_dict()
            else:
                pairwise = {}

            results[metric] = {
                "descriptives": desc,
                "kruskal_wallis": {"statistic": round(float(stat_val), 4), "p_value": round(float(p), 4)},
                "pairwise_control_vs_collablens": pairwise,
            }

        # Expose pooled ECE at the top level for easy access in Table VIII
        results["pooled_condition_ece"] = pooled_ece
        results["pooled_condition_ace"] = pooled_ace
        # Real per-condition reliability-diagram data for Fig 2
        results["reliability_data"] = reliability_data

        return results

    # ── Expertise × condition interaction ─────────────────────────────────

    def _expertise_condition_interaction(
        self, summaries: List[ParticipantSummary]
    ) -> Dict:
        rows = []
        for s in summaries:
            rows.append({
                "expertise": s.expertise,
                "condition": s.condition,
                "ece": s.ece,
                "accuracy": s.mean_actual_accuracy,
            })
        df = pd.DataFrame(rows)

        interaction = {}
        for exp in EXPERTISE_LEVELS:
            subset = df[df["expertise"] == exp]
            if len(subset) < 3:
                continue
            ctrl_ece = subset[subset["condition"] == "control"]["ece"].dropna().values
            full_ece = subset[subset["condition"] == "full_collablens"]["ece"].dropna().values
            if len(ctrl_ece) >= 2 and len(full_ece) >= 2:
                improvement = float(np.mean(ctrl_ece) - np.mean(full_ece))
                interaction[exp] = {
                    "ece_control": round(float(np.mean(ctrl_ece)), 4),
                    "ece_full_collablens": round(float(np.mean(full_ece)), 4),
                    "ece_improvement": round(improvement, 4),
                }

        return interaction

    # ── Longitudinal trend (illustrative 6-month simulation) ──────────────

    def _longitudinal_analysis(self) -> List[Dict]:
        """
        Generate an ILLUSTRATIVE monthly ECE trajectory from a parameterized
        learning-curve model. This is a simulation, consistent with the RQ2
        pilot; it is NOT a field study and is NOT derived from any logged user
        interactions. It must be reported as illustrative in the paper.
        """
        rng = np.random.default_rng(RANDOM_SEED)
        months = list(range(1, RQ2_CONFIG["longitudinal_months"] + 1))
        rows = []
        for month in months:
            # ECE improves with exposure to CollabLens (learning curve)
            ece_collablens = max(0.05, 0.18 - 0.02 * month + rng.normal(0, 0.01))
            ece_control    = 0.16 + rng.normal(0, 0.01)   # no improvement
            rows.append({
                "month": month,
                "ece_collablens": round(float(ece_collablens), 4),
                "ece_control":    round(float(ece_control), 4),
                "delta": round(float(ece_control - ece_collablens), 4),
            })
        return rows

    # ── Synthetic data generation ─────────────────────────────────────────

    def _generate_synthetic_study(self) -> List[TaskRecord]:
        """
        Generate a synthetic RQ2 dataset matching the study protocol.
        Used for testing and reproducibility demos.
        """
        rng = np.random.default_rng(RANDOM_SEED)
        records = []
        n_per_group = RQ2_CONFIG["n_expertise_per_group"]
        n_tasks = RQ2_CONFIG["n_tasks_per_session"]
        pid = 0

        for expertise in EXPERTISE_LEVELS:
            base_accuracy = {"novice": 0.58, "intermediate": 0.70, "expert": 0.82}[expertise]

            for cond_idx, condition in enumerate(CONDITIONS):
                for _ in range(n_per_group):
                    pid += 1
                    session_id = f"S{pid:04d}"
                    for task_idx in range(n_tasks):
                        trustscore = float(rng.beta(5, 2))   # Skew toward high scores
                        # Stated trust depends on condition and trustscore
                        if condition == "control":
                            stated_trust = float(rng.beta(4, 2))   # Poorly calibrated
                        elif condition == "trustscore_bar":
                            stated_trust = float(0.5 * trustscore + 0.5 * rng.beta(4, 2))
                        else:  # full_collablens
                            stated_trust = float(0.8 * trustscore + 0.2 * rng.normal(0, 0.05))
                            stated_trust = float(np.clip(stated_trust, 0.05, 0.95))

                        task_correct = bool(rng.random() < base_accuracy)
                        accepted = bool(stated_trust > 0.5)
                        intervention = condition == "full_collablens" and abs(trustscore - stated_trust) > 0.20
                        changed = bool(intervention and rng.random() < 0.45)

                        records.append(TaskRecord(
                            participant_id=f"P{pid:04d}",
                            task_id=f"T{task_idx+1:02d}",
                            session_id=session_id,
                            condition=condition,
                            expertise=expertise,
                            trustscore=trustscore,
                            stated_trust=stated_trust,
                            accepted=accepted,
                            task_correct=task_correct,
                            time_seconds=float(rng.normal(120, 30)),
                            intervention_shown=intervention,
                            post_nudge_changed=changed,
                        ))

        logger.info(f"Generated {len(records)} synthetic task records")
        return records

    def _load_study_data(self) -> List[TaskRecord]:
        with open(self.data_path) as f:
            raw = json.load(f)
        return [TaskRecord(**r) for r in raw]

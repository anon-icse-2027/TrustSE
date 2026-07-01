#!/usr/bin/env bash
# =============================================================================
# reproduce.sh  --  Offline reproduction of the TrustSE paper's results.
#
#   * No API keys, no network access, no GPU.
#   * Reproduces from the RELEASED clean benchmark
#       data/trab/trab_test_clean.json   (265 snippets, 67.2% defect)
#   * Runtime ~6 minutes on a modern laptop (Pylint/Bandit/Radon dominate).
#
# This is the canonical replication path. (scripts/run_all_experiments.sh is a
# fast SMOKE TEST on synthetic data and does NOT reproduce the paper.)
#
# Prerequisite:  pip install -e .  &&  pip install -r requirements-pinned.txt
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
export PYTHONHASHSEED=42

CLEAN=data/trab/trab_test_clean.json
BL=results/rq1/baselines_clean.csv

echo "[0/5] sanity check (package import + clean data present)"
python -c "import trustse" 2>/dev/null || { echo "ERROR: run 'pip install -e .' first"; exit 1; }
test -f "$CLEAN" || { echo "ERROR: missing $CLEAN"; exit 1; }

echo "[1/5] real static-analysis baselines (Bandit / Pylint / Radon) on the clean set"
python scripts/run_real_baselines.py --data "$CLEAN" --output "$BL"

echo "[2/5] RQ1: defect prediction  ->  Tables I-II, Fig 3  (writes per_snippet_<ts>.csv)"
python experiments/rq1_defect_prediction.py --data "$CLEAN" --baselines "$BL" --seed 42

echo "[3/5] RQ2: trust calibration  ->  Table III  (simulated pilot, fixed seed)"
python experiments/rq2_trust_calibration.py

echo "[4/5] RQ3: MetaTest-AI fault detection  ->  Table IV  (synthetic SUTs, fixed seed)"
python experiments/rq3_ai_testing.py

echo "[5/5] supplementary analyses + figures (re-aggregate cached per-snippet scores)"
PS="$(ls -t results/rq1/per_snippet_*.csv 2>/dev/null | head -1)"
test -n "$PS" || { echo "ERROR: no per_snippet_*.csv produced by step [2/5]"; exit 1; }
echo "      per-snippet file: $PS"
python scripts/ablation_and_domination.py --data "$PS" \
    --dims dim_syntactic dim_semantic dim_api_validity dim_security dim_testability dim_behavioral dim_style \
    --label-col has_defect
python experiments/aggregator_comparison.py --per-snippet "$PS"
python experiments/epsilon_sensitivity.py   --per-snippet "$PS"
python scripts/generate_figures.py

# RQ1 scores real GitHub snippets by executing them; a few do file I/O and leave
# stray files in the repo root. Remove those deterministic side-effect artifacts.
rm -f '!@#$%' 'a' 'hello world'

cat <<'SUMMARY'

=============================================================================
Done. Check these against the paper:
  RQ1  TrustScore AUC = 0.777   |  SonarQube 0.371, Pylint 0.374  (anti-predictive, below chance)
       Ablation peak (5D) = 0.828      headline (7D) = 0.777
  RQ2  pooled ECE: CollabLens 0.079 < control 0.098 < bare score 0.123
  RQ3  MetaTest-AI FDR = 0.725  (vs coverage baselines 0.43-0.63)
  Outputs: results/   Figures: figures/
=============================================================================
SUMMARY

#!/usr/bin/env bash
# scripts/run_all_experiments.sh
# --------------------------------
# SMOKE TEST ONLY -- this does NOT reproduce the paper.
# It runs the experiments on small SYNTHETIC inputs to check the pipeline wiring.
# To reproduce the paper's numbers from the released clean TRAB set, use the
# canonical offline script in the repo root:
#
#     bash reproduce.sh
#
# Usage (smoke test):
#   bash scripts/run_all_experiments.sh           # synthetic wiring check
#   bash scripts/run_all_experiments.sh --quick   # 50 synthetic snippets/system

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT"

QUICK=false
if [[ "${1:-}" == "--quick" ]]; then
  QUICK=true
  N_SNIPPETS=50
  echo "[INFO] Quick mode: using 50 synthetic snippets"
else
  N_SNIPPETS=200
fi

PYTHONPATH="$ROOT" python -c "import trustdev" 2>/dev/null || {
  echo "[ERROR] trustdev package not found. Run: pip install -e ."
  exit 1
}

echo ""
echo "========================================="
echo " TrustSE — Full Experiment Replication"
echo " $(date)"
echo "========================================="

# ── RQ1: Defect Prediction ────────────────────────────────────────────────
echo ""
echo "[1/3] Running RQ1: Defect Prediction"
PYTHONPATH="$ROOT" python experiments/rq1_defect_prediction.py \
  --n-snippets "$N_SNIPPETS" \
  --seed 42
echo "[1/3] RQ1 complete → results/rq1/"

# ── RQ2: Trust Calibration ────────────────────────────────────────────────
echo ""
echo "[2/3] Running RQ2: Trust Calibration Study"
PYTHONPATH="$ROOT" python experiments/rq2_trust_calibration.py
echo "[2/3] RQ2 complete → results/rq2/"

# ── RQ3: AI System Testing ────────────────────────────────────────────────
echo ""
echo "[3/3] Running RQ3: AI System Testing"
PYTHONPATH="$ROOT" python experiments/rq3_ai_testing.py
echo "[3/3] RQ3 complete → results/rq3/"

# ── Figures ───────────────────────────────────────────────────────────────
echo ""
echo "[fig] Generating paper figures..."
PYTHONPATH="$ROOT" python scripts/generate_figures.py
echo "[fig] Figures saved → figures/"

echo ""
echo "========================================="
echo " All experiments complete!"
echo " Results: $ROOT/results/"
echo " Figures: $ROOT/figures/"
echo "========================================="

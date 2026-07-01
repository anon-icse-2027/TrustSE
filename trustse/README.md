# TrustSE: Calibrating Trust in AI-Generated Code When Static Analyzers Mislead

Replication package for the ICSE 2027 submission (HotCRP #1503).
**Double-anonymous** — see *Anonymity* below.

## Result in one paragraph

On **TRAB** (265 AI-generated Python snippets, 67.2% defective), established
static analyzers are **worse than chance** at flagging defects in AI-generated
code: a SonarQube-style score gives AUC = **0.371** and Pylint = **0.374**, both
below 0.50 (the *anti-prediction* finding, confirmed with DeLong's test). A
learned 7-dimension **TrustScore** reaches AUC = **0.777**. This package
reproduces every table and figure **offline in about 6 minutes**.

## Quick start (offline, no API keys)

```bash
pip install -e .
pip install -r requirements-pinned.txt
bash reproduce.sh
```

`reproduce.sh` runs the real Bandit/Pylint/Radon baselines, RQ1–RQ3, the
supplementary analyses, and the figures on the released clean benchmark, then
prints the numbers to check against the paper.

## Two tiers: construction vs. reproduction

* **Reproduction** (Stages 3–6) is fully **offline** and uses the released
  `data/trab/trab_test_clean.json` (265 snippets). This is what `reproduce.sh`
  runs. **No tokens required.**
* **Construction** (Stages 1–2) rebuilds the dataset from GitHub and needs
  `GITHUB_TOKEN` + `ANTHROPIC_API_KEY`. You do **not** need it to reproduce the
  paper; it is included for transparency.

### Stage 0 — environment
```bash
pip install -e ".[dev]"
pip install -r requirements-pinned.txt        # pinned, Python 3.12
pip install bandit pylint radon               # static-analysis baselines
export PYTHONHASHSEED=42
```

### Stages 1–2 — dataset construction (optional; needs tokens)
```bash
export GITHUB_TOKEN=...   ANTHROPIC_API_KEY=...
python scripts/collect_trab_dataset.py
python scripts/calibrate_annotator.py --data data/trab/trab_raw.json --n 50
python scripts/extend_trab_dataset.py --existing data/trab/trab_dataset.json --n-new 400 --output data/trab/
# provenance filtering -> clean set (answers reviewer objection on AI-attribution)
python scripts/grade_attribution_signal.py --data data/trab/trab_test.json --out attribution_graded.csv
python scripts/annotate_attribution.py   --sheet attribution_graded_tierB.csv
python scripts/validate_attribution.py score --sheet attribution_graded_tierB.csv --graded attribution_graded.csv
python scripts/build_clean_trab.py --data data/trab/trab_test.json \
    --graded attribution_graded.csv --tierb attribution_graded_tierB.csv \
    --out data/trab/trab_test_clean.json      # -> 265 snippets + _provenance.csv
```

### Stages 3–6 — reproduction (offline; this is what `reproduce.sh` runs)
```bash
# 3) real baselines on the CLEAN set (NOTE: not the script's trab_test.json default)
python scripts/run_real_baselines.py --data data/trab/trab_test_clean.json --output results/rq1/baselines_clean.csv
# 4) main experiments (writes results/rq1/per_snippet_<ts>.csv)
python experiments/rq1_defect_prediction.py --data data/trab/trab_test_clean.json --baselines results/rq1/baselines_clean.csv --seed 42
python experiments/rq2_trust_calibration.py
python experiments/rq3_ai_testing.py
# 5) supplementary (all read the per_snippet_<ts>.csv from step 4)
python scripts/ablation_and_domination.py --data results/rq1/per_snippet_<ts>.csv \
    --dims dim_syntactic dim_semantic dim_api_validity dim_security dim_testability dim_behavioral dim_style --label-col has_defect
python experiments/aggregator_comparison.py --per-snippet results/rq1/per_snippet_<ts>.csv
python experiments/epsilon_sensitivity.py   --per-snippet results/rq1/per_snippet_<ts>.csv
# 6) figures
python scripts/generate_figures.py
```
(`reproduce.sh` auto-detects the latest `per_snippet_*.csv`, so there is no
timestamp to substitute by hand.)

### Stage 7 — tests & CLI
```bash
pytest tests/ -v
pytest tests/test_trustscore.py --cov=trustse.trustscore
trustse-score snippet.py --intent "Add two numbers"
```

> **`scripts/run_all_experiments.sh` is a SMOKE TEST, not a replication.** It runs
> on small synthetic inputs to check wiring. Use `reproduce.sh` for the paper.

## Claim → output → expected value

| Paper item | Produced by | Where / key | Expected |
|---|---|---|---|
| **Table I** (RQ1 main) | `rq1_defect_prediction.py` | `rq1_results_<ts>.json` → `technique_results` | TrustScore **0.777**; SonarQube **0.371**; Pylint **0.374**; Bandit 0.524; Cyclomatic 0.508; Random 0.425; Majority 0.500 |
| **Table II** (ablation) | `rq1_defect_prediction.py`, `ablation_and_domination.py` | `…json` → `ablation_study` | 1D 0.701 · 2D 0.718 · 3D 0.762 · 4D 0.770 · **5D 0.828 (peak)** · 6D 0.781 · **7D 0.777** |
| **Fig. 3** (ROC) | `generate_figures.py` | `figures/fig3_roc_curves.pdf` | TrustSE above chance; SonarQube & Pylint **below** the diagonal |
| **Table III** (RQ2 ECE) | `rq2_trust_calibration.py` | console + saved JSON | pooled ECE: CollabLens **0.079** < control 0.098 < bare score 0.123 |
| **Table IV** (RQ3 FDR) | `rq3_ai_testing.py` | console + saved JSON | MetaTest-AI **0.725** vs coverage baselines 0.43–0.63 |
| Leave-one-out | `ablation_and_domination.py` | console | contributing = **security, testability, api_validity** |
| Aggregator (§4.1.5) | `aggregator_comparison.py` | console | geometric 0.777; arithmetic Δ **+0.013 (n.s.)**; logistic-holdout 0.799; GBM-holdout 0.862; overfit gap −0.004 |
| ε-sensitivity | `epsilon_sensitivity.py` | console + JSON | **ROBUST** (ΔAUC 0.009); default ε=0.001 → 0.777 |
| Domination cost | `ablation_and_domination.py` | console | fires **181/265 = 68.3%** |
| **S1** (attribution FP) | `build_clean_trab.py` | `…_provenance.csv` | 265/299 retained (**88.6%**) |
| **S2–S3** (RQ1 stats, threshold) | `rq1_defect_prediction.py` | `…json` → `statistical_tests`, `threshold_sensitivity` | DeLong p-values; threshold sweep |
| **S4–S9** (fault-type, expertise, longitudinal, AIC, RQ3 stats) | `rq2_*`, `rq3_*` | each script's console + JSON | see the parent RQ output |

## Repository layout
```
trustse/            package: trustscore/ (7-dim scorer), evaluation/ (RQ1–3 + viz), metatest/, config.py
experiments/        RQ1–3 drivers, aggregator_comparison, epsilon_sensitivity, MR diagnostics
scripts/            run_real_baselines, ablation_and_domination, build_clean_trab, generate_figures, …
data/trab/          trab_test_clean.json (265, released) + provenance CSVs
tests/              pytest suite
reproduce.sh        canonical offline reproduction (use this)
results/, figures/  outputs
```

## Data & ethics
* **TRAB** = 265 AI-attributed Python functions mined from public GitHub commits,
  carved to function level and defect-labeled. Provenance-filtered from a
  299-snippet raw set (**88.6%** retained) to drop weak AI-attribution.
* **Python only** — every snippet is Python; multi-language is future work.
* **RQ2 and RQ3 are simulations.** RQ2 is a simulation-based calibration pilot
  (60 **simulated** participants, fixed seed) — **not** a human-subjects field
  study and **not** from logged interactions. RQ3 uses 20 **synthetic**
  systems-under-test. Both reproduce from seeds. See `DATA_AVAILABILITY.md`.

## Anonymity (double-anonymous review)
* No author names, emails, or institutional paths appear in this package.
* For review, link the anonymized mirror (e.g. `anonymous.4open.science`), not a
  personal GitHub account. Strip `.git/` before sharing.

## Determinism
`PYTHONHASHSEED=42` plus per-experiment seeds (RQ1 `--seed 42`). AUCs are stable
to three decimals; sub-1e-3 float differences can occur across BLAS builds.

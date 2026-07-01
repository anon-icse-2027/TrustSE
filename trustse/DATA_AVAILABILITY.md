# Data Availability

## Summary
This paper introduces **TRAB**, a benchmark of **265 AI-generated Python
functions** (67.2% containing at least one defect), and a replication package
that reproduces all results offline. Both are released with the submission.

## What is released
- `data/trab/trab_test_clean.json` — the 265-snippet evaluation benchmark behind
  every RQ1 number in the paper.
- `data/trab/*_provenance.csv` — per-snippet AI-attribution grading used to
  filter the raw set down to the clean set.
- Full source for the TrustScore scorer, the RQ1–RQ3 evaluations, the
  static-analysis baseline drivers, and all supplementary analyses.
- `reproduce.sh` — one command, offline, about 6 minutes.

## Provenance and construction
TRAB snippets are mined from **public GitHub commits** whose messages attribute
the code to an AI assistant. Commits are carved to function level, deduplicated,
and defect-labeled. A provenance-grading pass scores the strength of the
AI-attribution signal per snippet and removes weak-signal snippets, reducing a
299-snippet raw set to the **265-snippet clean set (88.6% retained)**. The
construction scripts (collection, annotator calibration, extension, provenance
grading) are included; rerunning them requires a `GITHUB_TOKEN` and an
`ANTHROPIC_API_KEY`. **Reproducing the paper's results requires neither** — it
runs entirely from the released clean set.

## Scope and simulation disclosures
- **Language.** All 265 snippets are **Python**. Cross-language generalization is
  explicitly future work.
- **RQ2 (trust calibration)** is a **simulation-based pilot**: 60 *simulated*
  participants from a parameterized trust-dynamics model with a fixed seed. It is
  **not** a human-subjects study, and its longitudinal trend is an *illustrative*
  simulation — **not** a field study and **not** logged user interactions.
- **RQ3 (AI-targeted testing)** uses **20 synthetic systems-under-test** with
  injected faults. Results reproduce from seeds.

## Licensing and ethics
- Code is released under the license in `LICENSE`.
- TRAB snippets originate from public GitHub repositories under their respective
  open-source licenses; the benchmark is distributed for **non-commercial
  research**, with per-snippet source-commit identifiers retained for attribution.
  No private repositories, personal data, or PII are included.
- The study uses only publicly available code; no human subjects were involved
  (RQ2 participants are simulated).

## Access
- **For double-anonymous review:** an anonymized mirror is linked from the
  submission (`anonymous.4open.science`); the package contains no author or
  institutional identifiers.
- **On acceptance:** dataset and code will be released at a public, citable
  location (archival DOI) under the licenses above.

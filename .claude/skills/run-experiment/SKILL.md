---
name: run-experiment
description: Run or add a reproducible Group A / Group B experiment in this repo - config file, fixed seeds, validation-only data, results logged with the commit hash. Use when asked to run, add or report an experiment, ablation or evaluation.
---

# Run an experiment

Experiments are `exp(...)` issues. They must be reproducible and must not touch test data during development.

## 1. Fix the plan first
Before looking at any result, write down in the issue: the hypothesis, the variables and levels, the dataset and
split, the metrics and the success threshold. Metrics and thresholds are fixed before looking at test results.

| Group | Varies | Held fixed |
|---|---|---|
| A | aggregation (VLAD+PCA / GeM / CLS), matcher config, heading error (0/10/30 deg), search radius R (3+ levels + full map), altitude and terrain strata | - |
| B | transmission interval (1/5/10 s), SNR (20/10/0 dB, AWGN + packet loss), random outages | best config from A |

Compare against the open-source baseline (Gurgu et al. 2022) where the issue says so.

## 2. Splits - the hard rule
- Use **dev** or **val** regions only. Thresholds and calibration come from **val** only.
- **Never** use the test split while developing or tuning. `guard_experiment_split(split)` in
  `uav_geoloc.feature_cache` raises on `split == "test"` unless `allow_test_split=True`. Don't pass that flag
  unless a human approved the final evaluation, and say so explicitly in the code and PR.
- Regions are geographically disjoint; don't leak tiles across splits.

## 3. Config, not constants
Put every parameter in a YAML under `configs/` (see `configs/uav_visloc_retrieval_val.yaml`,
`configs/group_b_rf_sim.yaml`). Include the seed. No hard-coded experiment constants in scripts. Add or extend a
config instead of editing code.

## 4. Run
```sh
uv run python scripts/run_experiment.py --config configs/<name>.yaml
```
Other entry points: `scripts/run_retrieval_ablation.py`, `scripts/run_synthetic.py`. Ask a human before running
anything that downloads large models or datasets. Feature extraction on GPU can go through the Colab flow
(`scripts/colab_run.py`, `scripts/extract_tile_features.py`) with the `.npz` tile cache.
Results go under `artifacts/` (git-ignored), logged with the commit hash (`git rev-parse HEAD`), config path and
seed. Don't commit outputs, weights, indexes or notebook outputs.

## 5. Report
- Metrics: success within 5/10/25/50 m, median/mean error, heading error, relative altitude error, time per
  frame, coverage, radius calibration, retrieval recall per R.
- Statistics: Wilson 95% CIs with flight-level bootstrap; paired McNemar / Wilcoxon (alpha = 0.05) with Holm
  correction; TOST for H1; mixed-effects logistic regression (flight random effect) for H2.
- Post a results table in the PR body ("Experiment results"): config file, commit hash, split, seed, numbers.
- Tests: any new metric or statistic needs exact-value unit tests (see `add-exact-value-test`).

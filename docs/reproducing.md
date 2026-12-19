# Reproducing Results

## 1. Environment & Dependencies

Requires Python `3.12`, the runtime dependencies in [requirements.txt](../requirements.txt) (`scikit-learn>=1.6`, `scipy>=1.14`, `pandas>=2.2`, `numpy>=2.0`, `lightgbm>=4.5`, `xgboost>=2.1`, `matplotlib>=3.9`), and the pinned dependencies in [requirements-lock.txt](../requirements-lock.txt) (`numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `scipy==1.18.1`, `matplotlib==3.11.2`). Installing [requirements-dev.txt](../requirements-dev.txt) (`pytest>=8.0`) enables the synthetic-data unit and schema-regression test suite under `tests/` (no KronoDroid zip required).

Both an earlier fresh shallow clone (`4,374 s`) and the refactored `src/` tree (`4,608.2 s`, exit `0`, Windows 11 CPU) reproduced `54/56` rows of [`metrics_summary.csv`](../results/tables/metrics_summary.csv) identically (`<= 0.0046`-pt diff on the remaining two `ET18` `random_70_30` rows due to multi-threaded tie-breaking) with matching figures under [`results/figures/`](../results/figures/accuracy_by_window.png). Standalone control, sensitivity, and ablation scripts were run in the primary working environment; across independent runs, `n_jobs=-1` tie-breaking can shift some means by `<= 0.01` pt (pass `--deterministic-rfecv` for bit-exact RFECV curves). Shared evaluation metrics, vectorized sparse bootstrap, `seen_unseen_decomposition`, expanding-CV splits, and `CANONICAL_BOOT_OFFSETS` live in [`src/eval_utils.py`](../src/eval_utils.py) while preserving baseline `BOOT_SEED` offsets for exact backward compatibility.

### Windows (PowerShell)
```powershell
git clone https://github.com/shrihxn/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests\ -v

git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv\Scripts\python.exe src\benchmark.py --mode baseline --no-timing-diff
```

### Linux / macOS (`bash`)
```bash
git clone https://github.com/shrihxn/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest tests/ -v

git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv/bin/python src/benchmark.py --mode baseline --no-timing-diff
```

*(Using `python -m venv .venv` + `pip install -r requirements-lock.txt` is equivalent; see [data/README.md](../data/README.md) for dataset terms.)*

## 2. Full Script Execution Order & Logged Runtimes

| Order | Script | Purpose | Logged Runtime | Outputs |
|---:|---|---|---:|---|
| 1 | [`audit_dataset.py`](../src/audit_dataset.py) | Raw date strings, intent filters & per-year counts | `< 5s` | [`real_device_audit.txt`](../results/diagnostics/real_device_audit.txt) |
| 2 | [`data_prep.py`](../src/data_prep.py) | Date clusters & sequential filtering cascade | `< 5s` | [`filtering_manifest.txt`](../results/diagnostics/filtering_manifest.txt), [`retained_families.txt`](../results/diagnostics/retained_families.txt) |
| 3 | [`benchmark.py`](../src/benchmark.py) | Primary 10-seed 5-model benchmark, CIs & decomposition | **`4,608.2s` (~77 min)** | [`metrics_summary.csv`](../results/tables/metrics_summary.csv), [`accuracy_decomposition.csv`](../results/tables/accuracy_decomposition.csv), [`run_log.txt`](../results/diagnostics/run_log.txt), [`results/figures/`](../results/figures/accuracy_by_window.png) |
| 4 | [`family_matched_controls.py`](../src/family_matched_controls.py) | Unified 10-seed family-matched shuffle control | **`2,450.0s` (~41 min)** | [`family_matched_control_summary.csv`](../results/tables/family_matched_control_summary.csv), [`family_matched_control_gaps.csv`](../results/tables/family_matched_control_gaps.csv) |
| 5 | [`feb29_sensitivity.py`](../src/feb29_sensitivity.py) | `'2/29/2008'` sensitivity (`10` seeds `ET18`) | **`2,348.5s` (~39 min)** | [`feb29_2008_sensitivity.csv`](../results/tables/feb29_2008_sensitivity.csv), [`feb29_2008_date_clusters.txt`](../results/diagnostics/feb29_2008_date_clusters.txt) |
| 6 | [`label_consistency_probe.py`](../src/label_consistency_probe.py) | Label-consistency ceiling & seed-42 inner-CV probe | **`202.5s` (~3 min)** | [`label_consistency_and_cv_probe.txt`](../results/diagnostics/label_consistency_and_cv_probe.txt) |
| 7 | [`cv_and_batch_diagnostics.py`](../src/cv_and_batch_diagnostics.py) | All-172 no-RFECV baseline, seeds 42–46 time-CV & `'6/15/18'` | **`419.1s` (~7 min)** | [`cv_and_june15_audit.txt`](../results/diagnostics/cv_and_june15_audit.txt) |
| 8 | [`ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | `ET500` vs `ET18`, date-grouped ladder & `'6/15/18'` scenarios | **`2,952.7s` (~49 min)** | [`et18_vs_et500.csv`](../results/tables/et18_vs_et500.csv), [`dedup_decomposition_ladder.csv`](../results/tables/dedup_decomposition_ladder.csv), [`june15_2018_scenarios.csv`](../results/tables/june15_2018_scenarios.csv) |
| 9 | [`make_figures.py`](../src/make_figures.py) | Summary baseline, extended & fast Pareto figures (CSV-only) | **`< 5s`** | [Summary figures](figures/accuracy_across_splits.png) (plus `results/figures/extended_*.png` and `results/figures/fast_speed_vs_accuracy.png` when those CSVs exist) |
| **Total** | **Steps 1–9 (baseline suite)** | **All active computational + audit steps** | **`12,981s` (~3 h 36 min)** | Pre-optimization logged baseline runtime (`~77 min` for Step 3; `~3.6 h` full baseline); subsequent runs benefit from RFECV disk caching, exact test-vector deduplication, vectorized bootstrap, and `O(nnz)` date-grouped partitioning |
| Opt. | [`extended_models.py`](../src/extended_models.py) (or `benchmark.py --mode extended`) | Extended models, tuning, time-RFECV, weights, calibration, AURC, Top-k, AUT | **`4,195.7s` (~70 min, `--seeds 42`)** | [`extended_metrics_summary.csv`](../results/tables/extended_metrics_summary.csv), [`extended_rejection_aut.csv`](../results/tables/extended_rejection_aut.csv) |
| Fast | [`fast_models.py`](../src/fast_models.py) (or `benchmark.py --mode fast`) | Collapsed `(vec, y)` training, `ET100_u` MDI selection, TF-IDF + Cosine-kNN + `XGB_u_exact_b64`, `FastDriftBlend` (all 5 regimes, 10 seeds) | **`1,416.6s` (~23.6 min)** | [`fast_metrics_summary.csv`](../results/tables/fast_metrics_summary.csv), [`fast_timing_log.csv`](../results/tables/fast_timing_log.csv), [`fast_vs_baseline_comparison.csv`](../results/tables/fast_vs_baseline_comparison.csv), [`fast_speed_vs_accuracy.png`](../results/figures/fast_speed_vs_accuracy.png) |

*\*Measured 10-seed `benchmark.py --mode fast` wall-clock breakdown (`42..51`, incl. `XGB_u_exact_b64`): `temporal_le2016` `329.73s` (`31.15s/seed` = **`5.83×`**, `12.67s/seed` excl. `XGB` = **`14.35×`** vs. baseline `181.75s/seed`), `random_70_30` `308.06s`, `dedup_random_70_30` `257.32s`, `dedup_temporal_le2016` `282.48s`, `non_generic_63` `232.89s`. `FastDriftBlend` logs end-to-end member sum (`28.54s/seed` temporal = **`6.37×`**). `--fast` runtimes for `extended_models.py` and the 3 control scripts remain **projected** pending full KronoDroid `--fast` runs. Baseline `--mode baseline` remains the CLI default for exact published table reproduction.*

## 3. CLI Flags & Reproducibility Options

- **[`src/benchmark.py`](../src/benchmark.py):**
  - `--mode {baseline,extended,fast,all}` (default `baseline`) — run baseline tables/figures, extended suite via `extended_models.run_extended_benchmark`, fast track via `fast_models.run_fast_benchmark`, or all three. Baseline temporal inference reuses `dedup_rows_with_inverse` for exact bit-for-bit identical predictions across deduplicated test vectors (`8,921 → 1,472`).
  - `--selector {mdi_et100,rfecv_u,none}` (default `mdi_et100`), `--no-gbdt`, and `--dataset {kronodroid,synthetic}` (default `kronodroid`) — pass-through options for `--mode fast` (and `all`).
  - `--cache-rfecv` / `--no-cache-rfecv` (also `FAMDRIFT_CACHE_RFECV=1|0`; caching defaults on) — cache `RFECV` `support_`, `n_features_`, and `cv_results_` under `results/cache/` (gitignored).
  - `--deterministic-rfecv` (also `FAMDRIFT_DETERMINISTIC_RFECV=1`) — sets `n_jobs=1` on `RFECV` estimators for bit-exact RFECV curves.
  - `--no-timing-diff` — omits wall-clock durations from [`run_log.txt`](../results/diagnostics/run_log.txt).
- **[`src/fast_models.py`](../src/fast_models.py):**
  - `--seeds` (space- or comma-separated integers), `--selector {mdi_et100,rfecv_u,none}` (default `mdi_et100`; caches masks under `results/cache/fast_sel_<hash>.npz`), `--no-gbdt` (omits `XGB_u_exact_b64` for a faster tree + Cosine-kNN suite), `--no-cache`, `--n-jobs` (default `-1`), `--skip-write`, `--no-timing-diff`, and `--dataset {kronodroid,synthetic}` (uses [`tests/synthetic_fixtures.py`](../tests/synthetic_fixtures.py) with no KronoDroid zip required).
  - Writes `results/tables/fast_metrics_summary.csv`, `results/tables/fast_timing_log.csv`, and `results/tables/fast_vs_baseline_comparison.csv` (leaving committed baseline CSVs untouched).
- **[`src/extended_models.py`](../src/extended_models.py):**
  - `--seeds` (space- or comma-separated integers; default `42..51`), `--cache-rfecv` / `--no-cache-rfecv`, `--deterministic-rfecv`, `--n-jobs` (default `-1`), `--rfecv-step` (default `10`), `--fast`, and `--skip-write` (run without writing `results/tables/extended_*.csv`).
  - `--fast` enables collapsed training (`collapse_exact_xy`), deduplicated evaluation (`dedup_rows_with_inverse`), cached `mdi_et100` selection, `XGBClassifier(max_bin=64)`, a smaller tuning grid, and `TemperatureScaling_2016` instead of slow GBDT `OOF_Sigmoid_CV3` refits (*projected ~2–4 min/seed*). Hyperparameter tuning results are persisted under `results/cache/tuned_params_<hash>.json` (gitignored) across repeated runs.
- **Control, sensitivity, and ablation scripts ([`src/family_matched_controls.py`](../src/family_matched_controls.py), [`src/feb29_sensitivity.py`](../src/feb29_sensitivity.py), [`src/ablations_and_date_controls.py`](../src/ablations_and_date_controls.py)):**
  - `--fast` — replaces `fit_rfecv_only` with cached `mdi_et100` selection (`select_features_fast`), fits `ExtraTreesClassifier` on collapsed `(vec, y)` rows, predicts on deduplicated unique vectors, and defaults output filenames to a `fast_` prefix (via `--output-prefix`) so canonical baseline CSVs are never overwritten (*projected combined ~10–16 min vs. ~129 min baseline*).
  - `--include-lgb` (`ablations_and_date_controls.py` only, default `False` under `--fast`) — includes `LightGBM` in the `june15_2018_scenarios` evaluation; omitted by default in `--fast` mode in favor of collapsed `ET` / `RF` / `XGB_u_exact_b64`.
- **[`src/data_prep.py`](../src/data_prep.py):**
  - `--no-timing-diff` — skips `run_timing_probe` so [`filtering_manifest.txt`](../results/diagnostics/filtering_manifest.txt) has no wall-clock timing diffs.
  - `--skip-manifest-write` — prints the manifest summary without overwriting `filtering_manifest.txt` or `retained_families.txt`.
- **[`src/make_figures.py`](../src/make_figures.py):**
  - `--mode {baseline,extended,fast,all}` (default `all`) — `baseline` generates `docs/figures/*.png`; `extended` generates `results/figures/extended_model_comparison.png` and `results/figures/extended_calibration_rejection_aut.png` (raising `FileNotFoundError` if `extended_metrics_summary.csv` or `extended_rejection_aut.csv` is missing); `fast` generates `results/figures/fast_speed_vs_accuracy.png` (raising `FileNotFoundError` if `fast_metrics_summary.csv` or `fast_timing_log.csv` is missing); `all` builds baseline figures and skips `extended` / `fast` figures with a notice when their CSVs are absent.
- **Diagnostic probes ([`src/cv_and_batch_diagnostics.py`](../src/cv_and_batch_diagnostics.py), [`src/label_consistency_probe.py`](../src/label_consistency_probe.py)):**
  - `--no-timing-diff` — omits wall-clock timing lines from `cv_and_june15_audit.txt` and `label_consistency_and_cv_probe.txt`.

## 4. Fast Track & Synthetic CI Verification

For iterative development and CI without the KronoDroid archive, [`tests/synthetic_fixtures.py`](../tests/synthetic_fixtures.py) provides `make_synthetic_kronodroid_frame(seed=42, n_rows=2400, n_families=12, n_perms=166)`, generating a deterministic KronoDroid-shaped dataset in `< 0.2s` that models exact duplicate bursts, the `6/15/2018` date cluster, `SMSreg` temporal prior shift, `GENERIC_FAMILIES` (`Agent`, `Malap`), cross-family vector collisions, and a pre-2015 absent family:

```powershell
# Run full synthetic unit test suite (no KronoDroid zip required)
.venv\Scripts\python.exe -m pytest tests\ -v

# Smoke-run the fast benchmark on the synthetic fixture without writing results/tables/
.venv\Scripts\python.exe src\fast_models.py --dataset synthetic --seeds 42 43 --skip-write

# Full KronoDroid fast track + Pareto figure (measured 23.6 min incl. XGB; add --no-gbdt to skip XGB)
.venv\Scripts\python.exe src\benchmark.py --mode fast
.venv\Scripts\python.exe src\make_figures.py --mode fast
```

## 5. Release & Tag Policy

This repository keeps **only the latest release and its single annotated git tag** (both locally and on `origin`). For every future release:
1. Bump `version` and `date-released` in [`CITATION.cff`](../CITATION.cff), commit, and push `main`.
2. Create and push the new annotated tag (`git tag -a vX.Y.Z -m "FAMDrift vX.Y.Z"` and `git push origin vX.Y.Z`).
3. Publish the new GitHub release marked `--latest` (`gh release create vX.Y.Z --title "FAMDrift vX.Y.Z" --notes-file ... --latest`) so it sits at the top of the releases list.
4. Delete all superseded GitHub releases (`gh release delete <old_tag> --yes`), then remove all superseded remote (`git push origin --delete <old_tag>`) and local (`git tag -d <old_tag>`) tags so only `vX.Y.Z` remains.

> **Note on `ET18` vs. `ET18_all172`:** Canonical `RFECV` + `ET(18)` (`28.07 ± 3.76%` pooled temporal accuracy in `metrics_summary.csv`) is distinct from the no-`RFECV` `ET18_all172` reference (`34.64 ± 14.34%` in `et18_vs_et500.csv`).

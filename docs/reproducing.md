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
| 9 | [`make_figures.py`](../src/make_figures.py) | Summary baseline & extended figures (CSV-only) | **`< 5s`** | [Summary figures](figures/accuracy_across_splits.png) (and `results/figures/extended_*.png` when extended CSVs exist) |
| **Total** | **Steps 1–9 (baseline suite)** | **All active computational + audit steps** | **`12,981s` (~3 h 36 min)** | Pre-optimization logged baseline runtime (`~77 min` for Step 3; `~3.6 h` full baseline); subsequent runs benefit from RFECV disk caching, vectorized bootstrap, and `O(nnz)` date-grouped partitioning |
| Opt. | [`extended_models.py`](../src/extended_models.py) (or `benchmark.py --mode extended`) | Extended models, tuning, time-RFECV, weights, calibration, AURC, Top-k, AUT | **`4,195.7s` (~70 min, `--seeds 42`)** | [`extended_metrics_summary.csv`](../results/tables/extended_metrics_summary.csv), [`extended_rejection_aut.csv`](../results/tables/extended_rejection_aut.csv) |

## 3. CLI Flags & Reproducibility Options

- **[`src/benchmark.py`](../src/benchmark.py):**
  - `--mode {baseline,extended,all}` (default `baseline`) — run baseline tables/figures, extended suite via `extended_models.run_extended_benchmark`, or both.
  - `--cache-rfecv` / `--no-cache-rfecv` (also `FAMDRIFT_CACHE_RFECV=1|0`; caching defaults on) — cache `RFECV` `support_`, `n_features_`, and `cv_results_` under `results/cache/` (gitignored).
  - `--deterministic-rfecv` (also `FAMDRIFT_DETERMINISTIC_RFECV=1`) — sets `n_jobs=1` on `RFECV` estimators for bit-exact RFECV curves.
  - `--no-timing-diff` — omits wall-clock durations from [`run_log.txt`](../results/diagnostics/run_log.txt).
- **[`src/extended_models.py`](../src/extended_models.py):**
  - `--seeds` (space- or comma-separated integers; default `42..51`), `--cache-rfecv` / `--no-cache-rfecv`, `--deterministic-rfecv`, `--n-jobs` (default `-1`), `--rfecv-step` (default `10`), and `--skip-write` (run without writing `results/tables/extended_*.csv`).
- **[`src/data_prep.py`](../src/data_prep.py):**
  - `--no-timing-diff` — skips `run_timing_probe` so [`filtering_manifest.txt`](../results/diagnostics/filtering_manifest.txt) has no wall-clock timing diffs.
  - `--skip-manifest-write` — prints the manifest summary without overwriting `filtering_manifest.txt` or `retained_families.txt`.
- **[`src/make_figures.py`](../src/make_figures.py):**
  - `--mode {baseline,extended,all}` (default `all`) — `baseline` generates `docs/figures/*.png`; `extended` generates `results/figures/extended_model_comparison.png` and `results/figures/extended_calibration_rejection_aut.png` (raising `FileNotFoundError` if `extended_metrics_summary.csv` or `extended_rejection_aut.csv` is missing); `all` builds baseline figures and skips extended figures with a notice when extended CSVs are absent.
- **Diagnostic probes ([`src/cv_and_batch_diagnostics.py`](../src/cv_and_batch_diagnostics.py), [`src/label_consistency_probe.py`](../src/label_consistency_probe.py)):**
  - `--no-timing-diff` — omits wall-clock timing lines from `cv_and_june15_audit.txt` and `label_consistency_and_cv_probe.txt`.

> **Note on `ET18` vs. `ET18_all172`:** Canonical `RFECV` + `ET(18)` (`28.07 ± 3.76%` pooled temporal accuracy in `metrics_summary.csv`) is distinct from the no-`RFECV` `ET18_all172` reference (`34.64 ± 14.34%` in `et18_vs_et500.csv`).

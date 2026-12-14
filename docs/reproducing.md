# Reproducing Results

## 1. Environment & Dependencies

Requires Python `3.12` and the pinned dependencies in [requirements-lock.txt](../requirements-lock.txt) (`numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `scipy==1.18.1`, `matplotlib==3.11.2`). Both an earlier fresh shallow clone (`4,374 s`) and the final refactored `src/` tree (`4,608.2 s`, exit `0`, Windows 11 CPU) reproduced `54/56` rows of [`metrics_summary.csv`](../results/tables/metrics_summary.csv) identically (`<= 0.0046`-pt diff on the remaining two `ET18` `random_70_30` rows due to multi-threaded tie-breaking) with matching figures under [`results/figures/`](../results/figures/accuracy_by_window.png). Standalone control, sensitivity, and ablation scripts were run in the primary working environment; across independent runs, `n_jobs=-1` tie-breaking can shift some means by `<= 0.01` pt.

### Windows (PowerShell)
```powershell
git clone https://github.com/nothingbutsilly/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv\Scripts\python.exe src\benchmark.py
```

### Linux / macOS (`bash`)
```bash
git clone https://github.com/nothingbutsilly/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv/bin/python src/benchmark.py
```

*(Using `python -m venv .venv` + `pip install -r requirements-lock.txt` is equivalent; see [data/README.md](../data/README.md) for dataset terms.)*

## 2. Full Script Execution Order & Logged Runtimes

| Order | Script | Purpose | Logged Runtime | Outputs |
|---:|---|---|---:|---|
| 1 | [`audit_dataset.py`](../src/audit_dataset.py) | Raw date strings, intent filters & per-year counts | `< 5s` | [`real_device_audit.txt`](../results/diagnostics/real_device_audit.txt) |
| 2 | [`data_prep.py`](../src/data_prep.py) | Date clusters & sequential filtering cascade | `< 5s` | [`filtering_manifest.txt`](../results/diagnostics/filtering_manifest.txt), [`retained_families.txt`](../results/diagnostics/retained_families.txt) |
| 3 | [`benchmark.py`](../src/benchmark.py) | Primary 10-seed 5-model benchmark, CIs & decomposition | **`4,822.4s` (~80 min)** | [`metrics_summary.csv`](../results/tables/metrics_summary.csv), [`accuracy_decomposition.csv`](../results/tables/accuracy_decomposition.csv), [`run_log.txt`](../results/diagnostics/run_log.txt), [`results/figures/`](../results/figures/accuracy_by_window.png) |
| 4 | [`family_matched_controls.py`](../src/family_matched_controls.py) | Unified 10-seed family-matched shuffle control | **`2,450.0s` (~41 min)** | [`family_matched_control_summary.csv`](../results/tables/family_matched_control_summary.csv), [`family_matched_control_gaps.csv`](../results/tables/family_matched_control_gaps.csv) |
| 5 | [`feb29_sensitivity.py`](../src/feb29_sensitivity.py) | `'2/29/2008'` sensitivity (`10` seeds `ET18`) | **`2,348.5s` (~39 min)** | [`feb29_2008_sensitivity.csv`](../results/tables/feb29_2008_sensitivity.csv), [`feb29_2008_date_clusters.txt`](../results/diagnostics/feb29_2008_date_clusters.txt) |
| 6 | [`label_consistency_probe.py`](../src/label_consistency_probe.py) | Label-consistency ceiling & seed-42 inner-CV probe | **`202.5s` (~3 min)** | [`label_consistency_and_cv_probe.txt`](../results/diagnostics/label_consistency_and_cv_probe.txt) |
| 7 | [`cv_and_batch_diagnostics.py`](../src/cv_and_batch_diagnostics.py) | All-172 no-RFECV baseline, seeds 42–46 time-CV & `'6/15/18'` | **`419.1s` (~7 min)** | [`cv_and_june15_audit.txt`](../results/diagnostics/cv_and_june15_audit.txt) |
| 8 | [`ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | `ET500` vs `ET18`, date-grouped ladder & `'6/15/18'` scenarios | **`2,952.7s` (~49 min)** | [`et18_vs_et500.csv`](../results/tables/et18_vs_et500.csv), [`dedup_decomposition_ladder.csv`](../results/tables/dedup_decomposition_ladder.csv), [`june15_2018_scenarios.csv`](../results/tables/june15_2018_scenarios.csv) |
| 9 | [`make_figures.py`](../src/make_figures.py) | Summary README figures (CSV-only) | **`< 5s`** | [Summary figures](figures/accuracy_across_splits.png) |
| **Total** | **Steps 1–9 (full suite)** | **All active computational + audit steps** | **`13,195s` (~3 h 40 min)** | Step 3 (`~73–80 min`) reproduces main tables; `~3.7 h` reproduces everything |

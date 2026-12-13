# Reproducing Results

## 1. Environment & Locked Dependencies

Requires Python `3.12` and exact pinned versions in [requirements-lock.txt](../requirements-lock.txt) (`numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `scipy==1.18.1`, `matplotlib==3.11.2`). Fresh-clone reproducibility verified on Windows 11 (CPU multi-threaded): a clean shallow clone of [`famdrift`](https://github.com/nothingbutsilly/famdrift) (`b50e2e9` / `v1.1.2`), fresh `.venv`, and fresh KronoDroid clone ran [`run_all.py`](../scripts/run_all.py) in `4,374 s` (`72 min 54 s`, exit `0`), reproducing `54/56` rows of [`metrics_summary.csv`](../results/metrics_summary.csv) identically, with a max absolute diff of `0.0046` pt across the remaining two `ET18` `random_70_30` rows (`L37` `all_67_families`, `L38` `matched_2017_2020_38_fams`) and byte-identical PNG figures ([fig_accuracy_by_window.png](../results/fig_accuracy_by_window.png) .. [fig_rfecv_curves_seed42.png](../results/fig_rfecv_curves_seed42.png)). The standalone control, sensitivity, diagnostics, sanity, and round-3 scripts were not rerun in a fresh clone. Across independent runs, `n_jobs=-1` tie-breaking can shift some means by `<= 0.01` pt.

### Windows (PowerShell)
```powershell
git clone https://github.com/nothingbutsilly/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv\Scripts\python.exe scripts\run_all.py
```

### Linux / macOS (`bash`)
```bash
git clone https://github.com/nothingbutsilly/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv/bin/python scripts/run_all.py
```

*(Using standard `python -m venv .venv` + `pip install -r requirements-lock.txt` is equivalent; see [data/README.md](../data/README.md) for dataset terms.)*

## 2. Full Script Execution Order & Logged Runtimes

The table below lists every active script in chronological execution order (`legacy` exploratory scripts [`run_random_baseline.py`](../scripts/run_random_baseline.py), [`run_temporal_suite.py`](../scripts/run_temporal_suite.py), and [`run_model_comparison.py`](../scripts/run_model_comparison.py) are superseded and excluded from reproduction).

| Order | Script | Purpose | Logged Runtime | Outputs |
|---:|---|---|---:|---|
| 1 | [`inspect_kronodroid.py`](../scripts/inspect_kronodroid.py) | Raw zip schema, dtypes & null check | `< 5s` | [`results/audits/kronodroid_columns_raw.txt`](../results/audits/kronodroid_columns_raw.txt) |
| 2 | [`diagnose_kronodroid.py`](../scripts/diagnose_kronodroid.py) | Schema overlaps, SHA-256 dedup & date audit | `< 5s` | Stdout audit only |
| 3 | [`audit_real_device.py`](../scripts/audit_real_device.py) | Raw date strings, intent filters & per-year counts | `< 5s` | [`results/audits/real_device_audit.txt`](../results/audits/real_device_audit.txt) |
| 4 | [`step0_step1_prepare.py`](../scripts/step0_step1_prepare.py) | Step 0 date clusters & Step 1 filtering cascade | `< 5s` | [`step0_step1_manifest.txt`](../results/step0_step1_manifest.txt), [`kept_families.txt`](../results/kept_families.txt) |
| 5 | [`run_all.py`](../scripts/run_all.py) | Primary 10-seed 5-model benchmark, CIs & decomposition | **`4,822.4s` (~80 min)** | [`metrics_summary.csv`](../results/metrics_summary.csv), [`decomposition_et18.csv`](../results/decomposition_et18.csv), [`run_log.txt`](../results/run_log.txt), full-res figures |
| 6 | [`run_family_matched_control.py`](../scripts/run_family_matched_control.py) | Unified 10-seed family-matched shuffle control | **`2,450.0s` (~41 min)** | [`family_matched_control_summary.csv`](../results/family_matched_control_summary.csv), [`family_matched_control_gaps.csv`](../results/family_matched_control_gaps.csv) |
| 7 | [`run_229_sensitivity.py`](../scripts/run_229_sensitivity.py) | `'2/29/2008'` sensitivity (`10` seeds `ET18`) | **`2,348.5s` (~39 min)** | [`sensitivity_keep_2_29_2008.csv`](../results/sensitivity_keep_2_29_2008.csv), [`audit_2008_date_clusters.txt`](../results/audit_2008_date_clusters.txt) |
| 8 | [`run_sanity_checks.py`](../scripts/run_sanity_checks.py) | Label-consistency ceiling & seed-42 inner-CV probe | **`202.5s` (~3 min)** | [`sanity_checks_d10_d11.txt`](../results/sanity_checks_d10_d11.txt) |
| 9 | [`run_round2_diagnostics.py`](../scripts/run_round2_diagnostics.py) | All-172 no-RFECV baseline, seeds 42–46 time-CV & `6/15/18` | **`419.1s` (~7 min)** | [`round2_item2_item6_audit.txt`](../results/round2_item2_item6_audit.txt) |
| 10 | [`run_round3_experiments.py`](../scripts/run_round3_experiments.py) | `ET500` vs `ET18`, date-grouped ladder & `6/15/18` scenarios | **`2,952.7s` (~49 min)** | [`round3_et500_vs_et18.csv`](../results/round3_et500_vs_et18.csv), [`date_grouped_ladder.csv`](../results/date_grouped_ladder.csv), [`round3_615_scenarios.csv`](../results/round3_615_scenarios.csv) |
| 11 | [`make_readme_figures.py`](../scripts/make_readme_figures.py) | Compact README summary figures (CSV-only) | **`< 5s`** | [Fig. 1](figures/fig1_et18_regimes.png) .. [Fig. 5](figures/fig5_top3_family_share.png) |
| **Total** | **Steps 1–11 (full pipeline)** | **Sum of all logged computational + audit steps** | **`13,195s` (~3 h 40 min)** | Note: Step 5 (`~80 min`) reproduces main tables; `~3.7–4 h` reproduces all suites |

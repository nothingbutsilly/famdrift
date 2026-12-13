# Reproducing Results

## 1. Environment & Locked Dependencies

Requires Python `3.12` and exact pinned versions in [requirements-lock.txt](../requirements-lock.txt) (`numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `scipy==1.18.1`, `matplotlib==3.11.2`). Verified on Windows 11 with clean-venv smoke checks (CPU multi-threaded).

### Windows (PowerShell)
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv\Scripts\python.exe scripts\run_all.py
```

### Linux / macOS (`bash`)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv/bin/python scripts/run_all.py
```

*(Using standard `python -m venv .venv` + `pip install -r requirements-lock.txt` is equivalent; see [data/README.md](../data/README.md) for dataset terms.)*

## 2. Logged Runtimes & Script Execution Order

| Step | Script | Logged Runtime | Outputs |
|---|---|---:|---|
| Raw audits | [`inspect_kronodroid.py`](../scripts/inspect_kronodroid.py), [`audit_real_device.py`](../scripts/audit_real_device.py) | `< 10s` combined | [`results/audits/kronodroid_columns_raw.txt`](../results/audits/kronodroid_columns_raw.txt), [`results/audits/real_device_audit.txt`](../results/audits/real_device_audit.txt) |
| Primary 10-seed benchmark | [`run_all.py`](../scripts/run_all.py) | **`4,822.4s` (~80.4 min)** | [`metrics_summary.csv`](../results/metrics_summary.csv), [`decomposition_et18.csv`](../results/decomposition_et18.csv), [`run_log.txt`](../results/run_log.txt), full-res figures |
| Family-matched shuffle control | [`run_family_matched_control.py`](../scripts/run_family_matched_control.py) | `10` seeds `ET18` | [`family_matched_control_summary.csv`](../results/family_matched_control_summary.csv), [`family_matched_control_gaps.csv`](../results/family_matched_control_gaps.csv) |
| `'2/29/2008'` sensitivity | [`run_229_sensitivity.py`](../scripts/run_229_sensitivity.py) | `10` seeds `ET18` | [`sensitivity_keep_2_29_2008.csv`](../results/sensitivity_keep_2_29_2008.csv), [`audit_2008_date_clusters.txt`](../results/audit_2008_date_clusters.txt) |
| Sanity checks (ceiling & time-CV) | [`run_sanity_checks.py`](../scripts/run_sanity_checks.py) | Seed-42 probe | [`sanity_checks_d10_d11.txt`](../results/sanity_checks_d10_d11.txt) |
| Round-2 all-172 & `6/15/2018` audit | [`run_round2_diagnostics.py`](../scripts/run_round2_diagnostics.py) | **`419.1s` (~7.0 min)** | [`round2_item2_item6_audit.txt`](../results/round2_item2_item6_audit.txt) |
| Round-3 `ET500`, date-grouped & scenarios | [`run_round3_experiments.py`](../scripts/run_round3_experiments.py) | **`2,952.7s` (~49.2 min)** | [`round3_et500_vs_et18.csv`](../results/round3_et500_vs_et18.csv), [`date_grouped_ladder.csv`](../results/date_grouped_ladder.csv), [`round3_615_scenarios.csv`](../results/round3_615_scenarios.csv) |
| README summary figures (CSV-only) | [`make_readme_figures.py`](../scripts/make_readme_figures.py) | **`< 5s`** (no KronoDroid clone needed) | [Fig 1](figures/fig1_et18_regimes.png) .. [Fig 5](figures/fig5_top3_family_share.png) |

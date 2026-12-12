# Android Malware Family Drift

Reproducible empirical evaluation of static Android malware family classification pipelines (starting with the `RFECV` + `ExtraTree` pipeline from **MAPFam**, Kumar et al., IEEE SIN 2021) under chronological splits, duplicate-sample leakage, and severe class imbalance using pre-extracted **KronoDroid** feature datasets.

> **Scope & Safety Notice:** This repository is a **pipeline-level study** evaluating static permission, intent-filter, and manifest-metadata features in KronoDroid (`aleguma/kronodroid`), **not** a test of MAPFam's API-package hypothesis (KronoDroid provides no API-package columns or raw APKs). No raw APK files or live malware binaries are downloaded or executed. Results and figures are archived under `results/`; interpretation is left out of this README.

## Repository Layout
```text
├── kronodroid_columns_raw.txt     # Raw schema, dtypes, and null counts (emulator & real_device)
├── real_device_audit.txt          # Raw date-string, intent-filter, and per-year family audit
├── requirements.txt               # Direct Python dependencies
├── requirements-lock.txt          # Exact pinned environment lock file
├── results/                       # Tidy CSVs, PNG figures, text logs, and README_results.txt
└── scripts/
    ├── inspect_kronodroid.py      # Raw schema dump & emulator vs. real_device diff
    ├── diagnose_kronodroid.py     # Consistency checks, null overlaps, SHA-256 dedup, date distributions
    ├── audit_real_device.py       # Raw date-string, intent-filter, and year-by-year family audit
    ├── step0_step1_prepare.py     # Step 0 date-cluster audit & Step 1 shared dataset cascade
    ├── run_random_baseline.py     # Standalone 5-seed random 70/30 baseline + duplicate audit
    ├── run_temporal_suite.py      # Temporal (<=2016 / <=2015), lookup-only, dedup, and 6/15/2018 sensitivity
    ├── run_model_comparison.py    # 5-model comparison with row-level bootstrap CIs
    └── run_all.py                 # Single end-to-end reproduction script (CSVs, CIs, decomposition, PNGs)
```

## Quickstart
1. Create a Python 3.12 virtual environment and install locked dependencies:
   ```powershell
   uv venv .venv --python 3.12
   uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
   ```
2. Clone the KronoDroid dataset into `data/kronodroid`:
   ```powershell
   git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
   ```
3. Run the complete pipeline:
   ```powershell
   .venv\Scripts\python.exe scripts\run_all.py
   ```

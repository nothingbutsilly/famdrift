# Android Malware Family Drift

Reproducible empirical evaluation of static Android malware family classification pipelines (starting with the `RFECV` + `ExtraTree` pipeline from **MAPFam**, Kumar et al., IEEE SIN 2021) under chronological splits, duplicate-sample leakage, and severe class imbalance using pre-extracted **KronoDroid** feature datasets.

> **Scope & Safety Notice:** This repository is a **pipeline-level study** evaluating static permission, intent-filter, and manifest-metadata features in KronoDroid (`aleguma/kronodroid`), **not** a test of MAPFam's API-package hypothesis (KronoDroid provides no API-package columns or raw APKs). No raw APK files or live malware binaries are downloaded or executed. Results and figures are archived under `results/`.

## Scope and Limitations
- **Unequal hyperparameter tuning across models:** LightGBM uses `learning_rate=0.02, n_estimators=250, num_leaves=31, min_child_samples=20, colsample_bytree=0.8` selected via 3-fold cross-validation on the training split (`<=2016`) after default settings collapsed (`29.35%` train accuracy). `ExtraTreesClassifier(18)`, `RandomForestClassifier(100)`, and `XGBoost(100)` use defaults; therefore, cross-model comparisons are not equally tuned baselines, and `ET(18)` is not the highest-scoring model in random (`RF100` is `+0.6` pts) or dedup-random (`LightGBM`/`RF100`/`XGBoost` are `+2.0` to `+2.7` pts).
- **Family-matched dedup evaluation:** The `(172-vector, MalFamily)` deduplicated random split spans `66` families, whereas the deduplicated temporal test set (`2017–2020`) contains `35` present families. `results/metrics_summary.csv` and `results/decomposition_et18.csv` therefore report both `all_66_families` and `matched_dedup_35_fams` (dedup-random restricted to test rows of those `35` families) alongside `dedup_temporal_le2016`.
- **Weak feature signal and cross-family collisions:** The `172` mapped static features lack API-package/bytecode signals, and many `2017–2020` vectors collide identically with vectors assigned to *other* families in `<=2016` (for example, all `27` novel `2017+` vectors of `Robtes` match other training families, giving `0%` temporal recall across all five models). Dedup-random accuracy (`54.0%` on 66 families for `ET18`) is consistent with both low feature discriminability and chronological shift.
- **APK-internal timestamps (`HighestModDate`):** KronoDroid's public CSV omits VirusTotal/in-the-wild first-seen dates and relies on file modification timestamps inside the APK (`HighestModDate`). Anomalous dates such as `'2/29/2008'` and `'1980-00-00'` were removed during cleaning (direct verification of the published *Computers & Security* journal PDF's timestamp-tampering discussion is tracked separately). Time-split findings apply strictly to these APK-internal timestamps.
- **Plot and metric interpretation:** Bar error bars display 95% `HighestModDate`-clustered bootstrap CIs uniformly across all regimes (random, dedup-random, and temporal) of the 10-seed ensemble mean and do not include between-seed standard deviation (tabulated separately in `results/metrics_summary.csv`). Effective sample sizes are far smaller than raw row counts (`8,921` pooled temporal test rows come from `1,472` unique feature vectors and `615` unique dates; `SMSreg` alone comprises `4,586` rows from `370` vectors). RFECV's random-fold CV plateau (`~83–84%` from ~27 features onward) aligns with random-split test accuracy (`84.8%`) but cannot detect the temporal drop (`28.1%`).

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

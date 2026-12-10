# Android Malware Family Drift

Reproducible empirical evaluation of static Android malware family classification pipelines (starting with the `RFECV` + `ExtraTree` pipeline from **MAPFam**, Kumar et al., IEEE SIN 2021) under chronological splits, duplicate-sample leakage, and severe class imbalance using pre-extracted **KronoDroid** feature datasets.

> **Safety notice:** This repository operates exclusively on pre-extracted CSV feature matrices from `aleguma/kronodroid`. No raw APK files or live malware binaries are downloaded or executed.

## Repository Layout
```text
├── kronodroid_columns_raw.txt     # Raw schema, dtypes, and null counts (emulator & real_device)
├── requirements.txt               # Python package requirements
└── scripts/
    ├── inspect_kronodroid.py      # Raw schema dump & emulator vs. real_device diff
    └── diagnose_kronodroid.py     # Consistency checks, null overlaps, SHA-256 dedup, date distributions
```

## Quickstart
1. Create a Python 3.12 virtual environment and install dependencies:
   ```powershell
   uv venv .venv --python 3.12
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
2. Clone the KronoDroid dataset into `data/kronodroid`:
   ```powershell
   git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
   ```
3. Run schema inspection and pre-modeling diagnostics:
   ```powershell
   .venv\Scripts\python.exe scripts\inspect_kronodroid.py
   .venv\Scripts\python.exe scripts\diagnose_kronodroid.py
   ```

## Pipeline Roadmap
- [x] Environment setup, schema inspection, and pre-modeling data diagnostics
- [ ] Static feature mapping and temporal/family cutoff specification
- [ ] Random-split baseline and train/test duplicate feature-vector audit
- [ ] Repeated stratified CV for minority-family stability
- [ ] Per-window chronological evaluation (Area-Under-Time)

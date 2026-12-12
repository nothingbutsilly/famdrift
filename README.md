# Android Malware Family Drift

Reproducible empirical evaluation of static Android malware family classification pipelines (starting with the `RFECV` + `ExtraTree` pipeline from **MAPFam**, Kumar et al., IEEE SIN 2021) under chronological splits, duplicate-sample leakage, and severe class imbalance using pre-extracted **KronoDroid** feature datasets.

> **Scope & Safety Notice:** This repository is a **pipeline-level study** evaluating static permission, intent-filter, and manifest-metadata features in KronoDroid (`aleguma/kronodroid`), **not** a test of MAPFam's API-package hypothesis (KronoDroid provides no API-package columns or raw APKs). No raw APK files or live malware binaries are downloaded or executed. Results and figures are archived under `results/`.

## Scope and Limitations
- **Unequal hyperparameter tuning across models:** LightGBM uses `learning_rate=0.02, n_estimators=250, num_leaves=31, min_child_samples=20, colsample_bytree=0.8` selected via 3-fold cross-validation on the training split (`<=2016`) after default settings collapsed (`29.35%` train accuracy). `ExtraTreesClassifier(18)`, `RandomForestClassifier(100)`, and `XGBoost(100)` use defaults; therefore, cross-model comparisons are not equally tuned baselines, and `ET(18)` is not the highest-scoring model in random (`RF100` is `+0.6` pts) or dedup-random (`LightGBM`/`RF100`/`XGBoost` are `+2.0` to `+2.7` pts).
- **Family-matched dedup evaluation (headline gap):** The `(172-vector, MalFamily)` deduplicated random split spans `66` families (`54.04%` Acc, `39.12%` Macro-F1 `[36.42, 40.47]` date CI), whereas the deduplicated temporal test set (`2017–2020`) contains `35` present families (`26.41%` Acc, `7.58%` Macro-F1 `[7.03, 11.11]`). `results/metrics_summary.csv` and `results/decomposition_et18.csv` report both `all_66_families` and `matched_dedup_35_fams` (`54.76%` Acc -> `26.41%`, a **`28.35`-pt** matched-dedup gap). Pooled chronological accuracy (`28.07%`, Macro-F1 `21.56%` `[14.73, 24.48]`) is dominated by `SMSreg` (`4,586/8,921` rows from `370` vectors; `41.37%` excluding `SMSreg`), and per-window `ET18` spans `15.72%` (`2017`), `44.12%` (`2018`), and `20.90%` (`2019–2020`).
- **Weak feature signal and cross-family collisions:** The `172` mapped static features lack API-package/bytecode signals, and many `2017–2020` vectors collide identically with vectors assigned to *other* families in `<=2016` (for example, all `27` novel `2017+` vectors of `Robtes` match other training families, giving `0%` temporal recall across all five models). Dedup-random accuracy (`54.0%` on 66 families for `ET18`) is consistent with both low feature discriminability and chronological shift.
- **APK-internal timestamps (`HighestModDate`), `'2/29/2008'` sensitivity, and `'6/15/2018'` cluster:** KronoDroid's public CSV omits VirusTotal/in-the-wild first-seen dates and relies on file modification timestamps inside the APK (`HighestModDate`). Invalid/out-of-range dates (`'1980-00-00'`, 1980, >2020) and `'2/29/2008'` (`898` raw rows vs. `70` for all other 2008 dates combined, predating Android 1.0, and spanning `47` labeled families led by `324` `Locker/SLocker Ransomware`, `126` `FakeApp`, `118` `Waps/Simhosy`, `49` `SMSreg`, and `37` `BankBot`) were removed empirically (`859` dropped at Step 4 after `6` null-family and `33` manifest-null rows). Keeping `'2/29/2008'` yields `68` families (`SmForw`, `14 -> 27` in `<=2016`) and pooled `ET18` accuracy `32.28%` (`SD = 9.92%`) against `28.07%` main (`39.85%` vs. `41.37%` excluding `SMSreg`), while the matched-dedup gap is `27.79` pts against `28.35` (`results/sensitivity_keep_2_29_2008.csv`). Separately, `'6/15/2018'` contributes `581 / 8,921` (`6.51%`) pooled temporal test rows across `21` shared families (`572/581` with `EarliestModDate == '1/1/1980'`), including `6` families absent from all other test dates (`results/round2_item2_item6_audit.txt`).
- **Date-clustered bootstrap CIs only (row CIs dropped) and residual Macro-F1 bias:** All CSVs and error bars report `HighestModDate`-clustered percentile bootstrap 95% CIs (`B=1000`) of the 10-seed ensemble mean (averaging the 10 seeds within each shared date-cluster replicate `b`; between-seed SD is excluded and tabulated separately). Row-level CIs were dropped because same-date near-duplicate campaigns violate i.i.d. sampling and independent per-seed row draws shrank CI width by ~$\sqrt{10}$. For Macro-F1, bootstrap resamples restrict `present` per draw to `present_labels[row_sums[present_labels] > 0]` so omitted rare families are excluded rather than injected as `0.0`; a small finite-sample bias remains when `n_test = 1` classes exist (`~0.6–0.7` pts downward on `dedup_random`, slight upward bias if omitted rare classes score `0%` F1).
- **RFECV inner CV and effective sample sizes:** Effective sample sizes are far smaller than raw row counts (`8,921` pooled temporal test rows come from `1,472` unique feature vectors and `615` unique dates). RFECV's random-fold CV over duplicate-heavy `<=2016` training rows plateaus near `~83–84%` from ~27 features onward—aligning with random-split test accuracy (`84.8%`) rather than detecting the temporal drop. An all-172 no-RFECV `ET18` baseline gives `34.64 ± 14.34%` pooled accuracy across 10 seeds (`46.43%` on seed 42, identical to time-ordered CV's `n_sel=172` probe; `42.18 ± 2.82%` excluding `SMSreg`), and time-ordered expanding CV across seeds `42–46` averages `32.62 ± 9.93%` (`41.11 ± 2.13%` excluding `SMSreg`), showing seed 42's `46.43%` jump reflects `ET18` `SMSreg` split variance while time-ordered CV mainly corrects the inner-CV estimate (`43.7–45.4%` vs. `83.4%`; `results/round2_item2_item6_audit.txt`).
- **Unified family-matched shuffle control (`scripts/run_family_matched_control.py`):** Evaluated under the same 10-seed (`42–51`), `66`-family dedup (`FakeNotify` dropped), matched-35, Kappa, and `HighestModDate`-clustered CI protocol (`ET18`). Holding each family's chronological `(n_train, n_test)` counts fixed on deduplicated rows yields `41.81%` (`shuffled`, date CI `[39.21, 44.51]`) vs. `26.41%` (`temporal`, `[21.98, 30.55]`), leaving a `15.40`-pt gap (`[11.76, 18.84]`; `20.39` pts excluding `SMSreg`) labeled **`chronological + date-cluster effects`** (since `shuffled` also breaks same-day duplicate/campaign clusters) and attributing `12.95` pts (`54.76% - 41.81%`) of the `28.35`-pt matched-dedup gap to family-proportion shift (`12.95 + 15.40 = 28.35`).

## Repository Layout
```text
├── kronodroid_columns_raw.txt     # Raw schema, dtypes, and null counts (emulator & real_device)
├── real_device_audit.txt          # Raw date-string, intent-filter, and per-year family audit
├── requirements.txt               # Direct Python dependencies
├── requirements-lock.txt          # Exact pinned environment lock file
├── results/                       # Tidy CSVs, PNG figures, text logs, and README_results.txt
└── scripts/
    ├── inspect_kronodroid.py          # Raw schema dump & emulator vs. real_device diff
    ├── diagnose_kronodroid.py         # Consistency checks, null overlaps, SHA-256 dedup, date distributions
    ├── audit_real_device.py           # Raw date-string, intent-filter, and year-by-year family audit
    ├── step0_step1_prepare.py         # Step 0 date-cluster audit & Step 1 shared dataset cascade
    ├── run_random_baseline.py         # Standalone 5-seed random 70/30 baseline + duplicate audit
    ├── run_temporal_suite.py          # Temporal (<=2016 / <=2015), lookup-only, dedup, and 6/15/2018 sensitivity
    ├── run_model_comparison.py        # 5-model comparison with row-level bootstrap CIs
    ├── run_all.py                     # Single end-to-end reproduction script (CSVs, CIs, decomposition, PNGs)
    ├── run_family_matched_control.py  # Unified 10-seed family-matched shuffle control & paired gap CIs
    ├── run_229_sensitivity.py         # '2/29/2008' / Earliest==Highest audit & 10-seed ET18 sensitivity
    ├── run_sanity_checks.py           # Train label-consistency ceilings & seed-42 RFECV inner-CV probe
    └── run_round2_diagnostics.py      # All-172 no-RFECV baseline, seeds 42-46 time-CV, & 6/15/2018 audit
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

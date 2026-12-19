# Methodology

## 1. Scope
This repository evaluates the static classification pipeline (`RFECV` + `ExtraTreesClassifier(n_estimators=18)` from **MAPFam**, Kumar et al., IEEE SIN 2021) on pre-extracted KronoDroid real-device static features (`real_malware_v1.zip`). KronoDroid contains **no API-package or API-call columns and no raw APKs**, so this study measures pipeline behavior under chronological splits, duplicate-vector leakage, class imbalance, and label-proportion shifts — **not** MAPFam's API-package hypothesis.

## 2. Dataset Filtering Cascade ([`data_prep.py`](../src/data_prep.py), [`filtering_manifest.txt`](../results/diagnostics/filtering_manifest.txt))
Starting from `41,382` raw rows in `real_malware_v1.csv`:
1. Drop `165` rows with null `MalFamily` -> `41,217`
2. Drop `367` rows with nulls in the `9` manifest/intent count columns -> `40,850`
3. Drop `442` rows with invalid/unparseable `HighestModDate`, year `<= 1980`, or year `> 2020` -> `40,408`
4. Drop `859` anomalous `'2/29/2008'` rows (predates Android 1.0; `898` raw rows vs `70` across all other 2008 dates combined; `39` already dropped in steps 1–2) -> `39,549`
5. Retain the `67` families with `>= 20` samples in `HighestModDate <= 2016` (dropping `1,115` rows / `2.82%`) -> **`38,434` shared filtered rows** (`29,513` in `<=2016`, `8,921` across `2017–2020`). A sensitivity check retaining `'2/29/2008'` is in [`feb29_2008_sensitivity.csv`](../results/tables/feb29_2008_sensitivity.csv).

## 3. Feature Set (`172` Static Features)
`6` numeric manifest/permission counts (`Activities`, `NrServices`, `NrIntReceivers`, `TotalIntentFilters`, `total_perm`, `nr_custom`) plus `166` binary standard Android permissions. All identifiers, hashes, VirusTotal scores, timestamps, file sizes, and `289` dynamic syscalls are excluded.

## 4. Splits and Controls ([`benchmark.py`](../src/benchmark.py), [`family_matched_controls.py`](../src/family_matched_controls.py), [`ablations_and_date_controls.py`](../src/ablations_and_date_controls.py))
Across `10` deterministic seeds (`42..51`):
- **Temporal (`<=2016` train -> `2017–2020` test):** `29,513` train rows (`67` families) tested per window (`2017` `n=4,668`, `2018` `n=3,797`, `2019–2020` `n=456`), pooled (`8,921`, `38` present families, `615` dates), excluding `'6/15/2018'` (`8,340`), and excluding `SMSreg` (`4,335`).
- **Random 70/30:** Stratified 70/30 split (`26,903` train / `11,531` test across `67` families), also evaluated on the `38` temporal test families for Macro-F1.
- **Deduplicated (`dedup`):** Exact `(172-vector, MalFamily)` pairs collapsed keeping earliest `HighestModDate` (`11,818` rows; `FakeNotify` with `1` row dropped for `>=3` CV splits -> `11,817` rows across `66` families: `10,480 <=2016`, `1,337 >2016` across `35` families; matched-35 random test evaluates on those `35` families, `n=3,154` mean).
- **Family-matched row-shuffled & date-grouped shuffled controls:** Preserve each family's chronological `(n_train, n_test)` counts while permuting row assignments (`shuffled`, `dedup_shuffled`) or whole `HighestModDate` clusters (`date_grouped_shuffled`, `dedup_date_grouped_shuffled`), yielding the four-step net drop `12.95 - 2.29 + 17.69 = 28.35` pts (`54.76%` -> `41.81%` -> `44.10%` -> `26.41%`): matching family proportions lowers accuracy by `12.95` pts, date-cluster grouping *raises* accuracy by `2.29` pts (while Macro-F1 moves `24.13% -> 20.50%`, overlapping CIs), leaving **`17.69` pts as the time-ordered split effect**.

## 5. Models & Feature Selection
Each split fits `RFECV` (`RandomForestClassifier(n_estimators=50)`, `step=5`, `StratifiedKFold(n_splits=3, shuffle=True)`, `scoring="accuracy"`) on the training fold only, then fits `5` models on identical selected features: `ET18` (`ExtraTreesClassifier(18)`), `ET18_bal` (`class_weight="balanced"`), `RF100` (`RandomForestClassifier(100)`), `XGBoost` (`n_estimators=100`, `tree_method="hist"`), and tuned `LightGBM` (`learning_rate=0.02, n_estimators=250, num_leaves=31, min_child_samples=20, colsample_bytree=0.8`). All-172 no-RFECV reference runs ([`et18_vs_et500.csv`](../results/tables/et18_vs_et500.csv)) compare `ET18_all172` against `ET500_all172` (`n_estimators=500`).

## 6. Metrics, Date-Clustered Bootstrap CIs, `†` Bias & Decomposition
- **Metrics:** Accuracy, Cohen's Kappa, Weighted-F1, and Macro-F1 over `present` test families (`f1_c[present].mean()`).
- **Date-clustered 95% CIs (`B=1000`):** Multinomial draws over unique `HighestModDate` strings (`BOOT_SEED=20261212`), averaging the `10` seed models within each cluster replicate `b`. In each replicate `b`, Macro-F1 filters `present` to `present_labels[row_sums[present_labels] > 0]` so omitted rare families are excluded rather than scored as `0.0`.
- **Upward Macro-F1 CI bias (`†`):** Excluding absent rare `0%`-F1 families in sparse date-cluster resamples shifts bootstrap Macro-F1 upward; any row whose point estimate sits in the bottom quarter (`(pt - lo) / (hi - lo) < 0.25`) is marked **`†`** in [results.md](results.md) and [limitations.md](limitations.md).
- **Accuracy decomposition (`Acc = a_u + s(a_s - a_u)`):** Splits overall accuracy into unseen-vector accuracy (`a_u`) plus seen-vector accuracy lift weighted by seen-vector test share `s` ([`accuracy_decomposition.csv`](../results/tables/accuracy_decomposition.csv)). In deduplicated regimes where `(172-vector, MalFamily)` pairs are unique, any train-test vector overlap carries a different family label by construction, so `a_s = 0%`.

## 7. Shared Evaluation, Fast Track & Extended Suite (`v1.2.0`–`v1.3.0`)
- **Shared utilities ([`eval_utils.py`](../src/eval_utils.py)):** Vectorized `scipy.sparse.csr_matrix` date-clustered bootstrap (`bootstrap_from_weights` with `int64` pair indexing), hoisted majority baselines, per-draw `active_present` Macro-F1 masking, `seen_unseen_decomposition`, `get_expanding_temporal_splits`, `aggregate_seed_and_boot_metrics`, and `CANONICAL_BOOT_OFFSETS` (preserving baseline `BOOT_SEED` offsets bit-for-bit).
- **Fast track ([`fast_models.py`](../src/fast_models.py)):**
  - *Exact compression:* `collapse_exact_xy` in [`data_prep.py`](../src/data_prep.py) collapses identical `(feature_vector, y)` training rows into weighted unique rows (`29,513 → 10,481`, `2.82×`), and `dedup_rows_with_inverse` deduplicates evaluation vectors (`8,921 → 1,472`, `6.06×`) with exact inverse mapping (also reused by baseline temporal inference).
  - *Fast selection & features:* `select_features_fast` supports cached `mdi_et100` (single `ExtraTreesClassifier(100)` MDI pass), `rfecv_u`, or `none`. `fit_transform_tfidf_permissions` applies train-only `TfidfTransformer` weighting to the `166` binary permission columns.
  - *Model suite:* `ET200_u_exact_172`, `ET200_u_p05_sel_mdi`, `ET200_u_tfidf`, `RF200_u_p05_tfidf`, `KNN5_cos_perms_u` (cosine kNN on permissions), `XGB_u_exact_b64` (`max_bin=64`), and `FastDriftBlend` (equal-weight probability average across component models, logging end-to-end member runtime sum).
- **Extended drift-resilient suite ([`extended_models.py`](../src/extended_models.py)):**
  - Per-fold label remapping with 67-column `predict_proba` padding so expanding temporal CV handles absent early families safely.
  - Models & ablations: `ET500_all172`, `ET500_reg`, expanding-CV tuned `RF500_tuned` / `LightGBM_tuned` / `XGBoost_tuned` (persisted in `results/cache/tuned_params_<hash>.json`), `LogReg_scaled_log1p`, `ET500_eng177` (`172 + 5` manifest ratio features), time-ordered RFECV (`acc`/`bacc`/`f1`), mean-1 normalized inverse-duplicate (`inv_dup`, `p=0.5`/`1.0`) and floored temporal recency weights, plus the `non_generic_63` evaluation slice (excluding `GENERIC_FAMILIES`).
  - Calibration & deployment metrics: `Uncalibrated`, `TemperatureScaling_2016`, and `OOF_Sigmoid_CV3` (NLL, Brier, ECE); risk-coverage rejection curves and AURC; Top-k accuracy vs. train-prior; and TESSERACT-style `equal_span` / `sample_weighted` AUT.

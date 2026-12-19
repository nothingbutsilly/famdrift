# Results Directory

Complete inventory of outputs in `results/` (`tables/`, `diagnostics/`, and `figures/`), generated from the 10-seed (`[42..51]`) evaluation on filtered KronoDroid `real_malware_v1.csv` (`38,434` samples, `67` families).

All `12` figures (full-resolution `benchmark.py` plots and compact multi-orientation `make_figures.py` summaries) live in [`figures/`](figures/). RFECV, selector, and hyperparameter-tuning caches live under `results/cache/` (gitignored).

> **Canonical `ET18` vs. `ET18_all172`:** Canonical `RFECV` + `ET(18)` (`28.07 ± 3.76%` pooled temporal accuracy in [`metrics_summary.csv`](tables/metrics_summary.csv)) uses `RFECV`-selected features and is distinct from no-`RFECV` `ET18_all172` (`34.64 ± 14.34%` in [`et18_vs_et500.csv`](tables/et18_vs_et500.csv)).

## Tables (`results/tables/`)

| File | Description | Source Script | Status |
|---|---|---|---|
| [metrics_summary.csv](tables/metrics_summary.csv) | 10-seed Acc, Kappa, WF1, MF1, oracle/maj baselines & date CIs (incl. `RFECV` `ET18`: `28.07 ± 3.76%`) | [`src/benchmark.py`](../src/benchmark.py) | canonical |
| [accuracy_decomposition.csv](tables/accuracy_decomposition.csv) | Exact `Acc = a_u + s(a_s - a_u)` decomposition for `ET18` | [`src/benchmark.py`](../src/benchmark.py) | canonical |
| [et18_vs_et500.csv](tables/et18_vs_et500.csv) | All-172 no-RFECV reference: `ET18_all172` (`34.64 ± 14.34%`) vs. `ET500_all172` (`30.11 ± 0.99%`) | [`src/ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | canonical |
| [june15_2018_scenarios.csv](tables/june15_2018_scenarios.csv) | `'6/15/2018'` three-scenario decomposition across all 5 models | [`src/ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | canonical |
| [dedup_decomposition_ladder.csv](tables/dedup_decomposition_ladder.csv) | Four-step matched-35 dedup ladder (`54.76 -> 41.81 -> 44.10 -> 26.41`) | [`src/ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | canonical |
| [date_grouped_control_summary.csv](tables/date_grouped_control_summary.csv) | 10-seed summary for `date_grouped_shuffled` (`full` & `dedup`) | [`src/ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | canonical |
| [family_matched_control_summary.csv](tables/family_matched_control_summary.csv) | Unified 10-seed family-matched shuffle vs. temporal summary | [`src/family_matched_controls.py`](../src/family_matched_controls.py) | canonical |
| [family_matched_control_gaps.csv](tables/family_matched_control_gaps.csv) | Paired date-clustered CIs on shuffle-minus-temporal gaps | [`src/family_matched_controls.py`](../src/family_matched_controls.py) | canonical |
| [feb29_2008_sensitivity.csv](tables/feb29_2008_sensitivity.csv) | 10-seed `ET18` sensitivity check keeping `'2/29/2008'` rows | [`src/feb29_sensitivity.py`](../src/feb29_sensitivity.py) | canonical |
| [per_family_recall.csv](tables/per_family_recall.csv) | Per-family recall, precision, unique vectors & overlap (`>=30` test rows) | [`src/benchmark.py`](../src/benchmark.py) | diagnostic |
| [top_family_shares.csv](tables/top_family_shares.csv) | Top-3 families, share %, unique vectors/pairs per window | [`src/benchmark.py`](../src/benchmark.py) | diagnostic |
| [dedup_family_counts.csv](tables/dedup_family_counts.csv) | Per-family counts before and after `(172-vec, MalFamily)` dedup | [`src/benchmark.py`](../src/benchmark.py) | diagnostic |
| [rfecv_curve_seed42.csv](tables/rfecv_curve_seed42.csv) | Seed-42 RFECV 3-fold CV accuracy vs. feature count | [`src/benchmark.py`](../src/benchmark.py) | diagnostic |
| [family_matched_control_runs.csv](tables/family_matched_control_runs.csv) | Per-seed runs (`42–51`) for family-matched control | [`src/family_matched_controls.py`](../src/family_matched_controls.py) | diagnostic |
| [family_matched_control_per_family.csv](tables/family_matched_control_per_family.csv) | Per-family recall across control arms | [`src/family_matched_controls.py`](../src/family_matched_controls.py) | diagnostic |
| [date_grouped_control_runs.csv](tables/date_grouped_control_runs.csv) | Per-seed runs (`42–51`) for date-grouped shuffle control | [`src/ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | diagnostic |
| [date_grouped_control_targets.csv](tables/date_grouped_control_targets.csv) | Per-family target vs. achieved test counts in date-grouped solver | [`src/ablations_and_date_controls.py`](../src/ablations_and_date_controls.py) | diagnostic |

## Diagnostics & Figures (`results/diagnostics/`, `results/figures/`)

| File | Description | Source Script |
|---|---|---|
| [filtering_manifest.txt](diagnostics/filtering_manifest.txt) | Top-6 date-cluster duplicate check and sequential filtering cascade | [`src/benchmark.py`](../src/benchmark.py) / [`src/data_prep.py`](../src/data_prep.py) |
| [retained_families.txt](diagnostics/retained_families.txt) | 67 retained families with `<=2016` and total sample counts | [`src/data_prep.py`](../src/data_prep.py) |
| [rfecv_curve_seed42.txt](diagnostics/rfecv_curve_seed42.txt) | Seed-42 RFECV 3-fold CV accuracy table | [`src/benchmark.py`](../src/benchmark.py) |
| [feb29_2008_date_clusters.txt](diagnostics/feb29_2008_date_clusters.txt) | `'2/29/2008'` reconciliation (`898 -> 859`) and `Earliest == Highest` audit | [`src/feb29_sensitivity.py`](../src/feb29_sensitivity.py) |
| [label_consistency_and_cv_probe.txt](diagnostics/label_consistency_and_cv_probe.txt) | Train label-consistency ceiling (`95.89%`) & seed-42 time-CV probe | [`src/label_consistency_probe.py`](../src/label_consistency_probe.py) |
| [cv_and_june15_audit.txt](diagnostics/cv_and_june15_audit.txt) | All-172 no-RFECV baseline, seeds 42–46 time-CV & `'6/15/2018'` audit | [`src/cv_and_batch_diagnostics.py`](../src/cv_and_batch_diagnostics.py) |
| [run_log.txt](diagnostics/run_log.txt) | Environment versions, LightGBM tuning log, train accuracies & runtime | [`src/benchmark.py`](../src/benchmark.py) |
| [kronodroid_definitions.txt](diagnostics/kronodroid_definitions.txt) | KronoDroid timestamp/label definitions (thesis extract; PDF pending) | Literature reference note |
| [real_device_audit.txt](diagnostics/real_device_audit.txt) | Raw date-string, intent-filter, and per-year family audit | [`src/audit_dataset.py`](../src/audit_dataset.py) |
| [accuracy_by_window.png](figures/accuracy_by_window.png) | Full-res plot: accuracy across splits and windows | [`src/benchmark.py`](../src/benchmark.py) |
| [macro_f1_by_window.png](figures/macro_f1_by_window.png) | Full-res plot: Macro-F1 over present families | [`src/benchmark.py`](../src/benchmark.py) |
| [accuracy_decomposition.png](figures/accuracy_decomposition.png) | Full-res plot: `Acc = a_u + s(a_s - a_u)` | [`src/benchmark.py`](../src/benchmark.py) |
| [rfecv_curves_seed42.png](figures/rfecv_curves_seed42.png) | Full-res plot: seed-42 RFECV curves | [`src/benchmark.py`](../src/benchmark.py) |
| [accuracy_across_splits.png](figures/accuracy_across_splits.png) | Summary plot: `ET(18)` accuracy across splits | [`src/make_figures.py`](../src/make_figures.py) `--mode baseline` |
| [dedup_gap_decomposition.png](figures/dedup_gap_decomposition.png) | Summary plot: matched-35 dedup gap ladder (`28.35` pts) | [`src/make_figures.py`](../src/make_figures.py) `--mode baseline` |
| [et18_vs_et500_variance.png](figures/et18_vs_et500_variance.png) | Portrait 2×1 plot: `ET(18)` vs. `ET(500)` variance | [`src/make_figures.py`](../src/make_figures.py) `--mode baseline` |
| [june15_2018_scenarios.png](figures/june15_2018_scenarios.png) | Summary plot: `'6/15/2018'` batch effect scenarios | [`src/make_figures.py`](../src/make_figures.py) `--mode baseline` |
| [top3_family_shares.png](figures/top3_family_shares.png) | Summary plot: Top-3 family share shift across windows | [`src/make_figures.py`](../src/make_figures.py) `--mode baseline` |

## Extended Outputs (Generated by `extended_models.py --seeds 42` & `make_figures.py --mode extended`)

Generated on filtered KronoDroid (`38,434` samples, `67` families) using Seed `42` (`--seeds 42`, `4,195.7 s`; single-seed runs emit `NaN` for between-seed `*_std`, while passing no `--seeds` runs all 10 seeds `[42..51]`):

| Output Path | Description | Source Script |
|---|---|---|
| [extended_metrics_summary.csv](tables/extended_metrics_summary.csv) | `233`-row Seed-42 extended suite (`ET500`, `ET500_reg`, tuned `RF500`/`LightGBM`/`XGBoost`, `LogReg_scaled_log1p`, time-ordered RFECV, `172+5` manifest ratios, `inv_dup`/recency weights, `non_generic_63`) with `CANONICAL_BOOT_OFFSETS` date CIs | [`src/extended_models.py`](../src/extended_models.py) `--seeds 42` |
| [extended_rejection_aut.csv](tables/extended_rejection_aut.csv) | `414`-row calibration (`Uncalibrated`, `TemperatureScaling_2016`, `OOF_Sigmoid_CV3` NLL/Brier/ECE), AURC & rejection curves, Top-k vs. train-prior, and equal-span / sample-weighted AUT | [`src/extended_models.py`](../src/extended_models.py) `--seeds 42` |
| [extended_model_comparison.png](figures/extended_model_comparison.png) | Extended model & ablation comparison (pooled temporal Accuracy + `excl_SMSreg` and Macro-F1 with date-clustered CIs) | [`src/make_figures.py`](../src/make_figures.py) `--mode extended` |
| [extended_calibration_rejection_aut.png](figures/extended_calibration_rejection_aut.png) | Extended probability calibration (ECE/NLL), risk-coverage abstention curves, and equal-span vs. sample-weighted AUT | [`src/make_figures.py`](../src/make_figures.py) `--mode extended` |

## Fast-Track Outputs (Generated by `benchmark.py --mode fast` & `make_figures.py --mode fast`)

Generated on filtered KronoDroid (`38,434` samples, `67` families) across all 10 seeds (`[42..51]`, 5 regimes incl. `XGB_u_exact_b64`, **`1,416.6 s` / `23.61 min`**; `temporal_le2016` = `329.73 s` / `31.15 s/seed`, **`5.83×`** incl. `XGB` and **`14.35×`** excl. `XGB` vs. baseline):

| Output Path | Description | Source Script |
|---|---|---|
| [fast_metrics_summary.csv](tables/fast_metrics_summary.csv) | `112×29` 10-seed fast suite (`ET200_u_exact_172`, `ET200_u_p05_sel_mdi`, `ET200_u_tfidf`, `RF200_u_p05_tfidf`, `KNN5_cos_perms_u`, `XGB_u_exact_b64`, `FastDriftBlend`) across `temporal_le2016` (7 windows), `random_70_30`, `dedup_random_70_30`, `dedup_temporal_le2016`, and `non_generic_63` with `CANONICAL_BOOT_OFFSETS` date CIs | [`src/fast_models.py`](../src/fast_models.py) / [`src/benchmark.py`](../src/benchmark.py) `--mode fast` |
| [fast_timing_log.csv](tables/fast_timing_log.csv) | `350×13` per-(regime, seed, model) `selector_sec`, `fit_sec`, `predict_sec`, and `total_sec` (`FastDriftBlend` logs end-to-end member sum: `28.54 s/seed` temporal) | [`src/fast_models.py`](../src/fast_models.py) / [`src/benchmark.py`](../src/benchmark.py) `--mode fast` |
| [fast_vs_baseline_comparison.csv](tables/fast_vs_baseline_comparison.csv) | `28×16` accuracy, Macro-F1, `excl_SMSreg`, and `speedup_x` deltas vs. committed baseline [`metrics_summary.csv`](tables/metrics_summary.csv) | [`src/fast_models.py`](../src/fast_models.py) / [`src/benchmark.py`](../src/benchmark.py) `--mode fast` |
| [fast_speed_vs_accuracy.png](figures/fast_speed_vs_accuracy.png) | `227.2 KB` 2-panel Pareto frontier: log-scale wall-clock time/seed vs. pooled/`excl_SMSreg` accuracy and Macro-F1 comparing fast track and baseline references | [`src/make_figures.py`](../src/make_figures.py) `--mode fast` |

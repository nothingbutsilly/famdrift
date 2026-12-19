# Canonical Results Reference

Lookup table for all headline metrics in `FAMDrift`. See [results/README.md](../results/README.md) for the complete file inventory and [methodology.md](methodology.md) / [limitations.md](limitations.md) for experimental protocols and caveats.

## Conventions
- **Confidence intervals:** Every `[lo, hi]` interval is a `HighestModDate`-clustered 95% percentile bootstrap CI (`B = 1000`) of the 10-seed (`42–51`) ensemble mean; `±` denotes between-seed standard deviation across those 10 seeds (excluded from CI width).
- **Canonical CI precedence (Three-CIs rule):** Where the same point estimate appears in multiple CSVs with small (`<= 0.34`-pt) Multinomial Monte Carlo differences from distinct `BOOT_SEED` offsets, **only the [`metrics_summary.csv`](../results/tables/metrics_summary.csv) CI is cited**:
  - `ET18` `POOLED_2017_2020` Accuracy (`28.0708%`): **`[22.88, 33.58]`** ([metrics_summary.csv](../results/tables/metrics_summary.csv) L22, `BOOT_SEED + 777 + sum(ord)`), rather than `[22.54, 33.67]` ([family_matched_control_summary.csv](../results/tables/family_matched_control_summary.csv) L2) or `[22.69, 33.87]` ([june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L2).
  - The same precedence applies to `ET18` `POOLED_2017_2020_excl_SMSreg` ([metrics_summary.csv](../results/tables/metrics_summary.csv) L32), `dedup_temporal_le2016` ([metrics_summary.csv](../results/tables/metrics_summary.csv) L57), Scenario A ([metrics_summary.csv](../results/tables/metrics_summary.csv) L22–L26), and Scenario C ([metrics_summary.csv](../results/tables/metrics_summary.csv) L27–L31).
- **`ET18` CI caveat:** `ET18` pooled CIs reflect test-date sampling uncertainty conditional on the 10 trained ensembles and exclude between-seed tree-sampling noise (`ET18_all172` spans `25.0–68.2%` across seeds `42–51`, `SD = 14.34%`). Always report `ET500_all172` (`30.11 ± 0.99% [24.21, 36.24]`) as the variance-stabilized reference alongside `ET18`.

- **Originating vs. verified commits:** `Baseline Commit` tracks the originating experiment commit where each row was frozen (`metrics_summary.csv` was additionally re-verified end-to-end in `v1.1.4` via `src/benchmark.py`, with `54/56` rows byte-identical and `<= 0.0046`-pt multi-threaded tie-break difference on L37–L38).

---

## Summary Table

| Category | Regime / Arm / Scope / Model | `n_test` (`fams`, `dates`) | Accuracy (%) ± SD [95% Date CI] | Cohen's Kappa (%) ± SD [95% Date CI] | Macro-F1 (%) ± SD [95% Date CI] | Source CSV & Line | Baseline Commit |
|---|---|---|---|---|---|---|---|
| **`ET18` Random Splits** | `random_70_30` \| `all_67_families` \| `ET18` | `11,531` (`67`, `2,122`) | **84.83** ± 0.22 [83.36, 86.23] | **83.24** ± 0.24 [81.67, 84.68] | **66.73** ± 0.75 [64.65, 67.98] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L37 | `0ea2d47` |
| **`ET18` Random Splits** | `random_70_30` \| `matched_2017_2020_38_fams` \| `ET18` | `11,531` (`38`, `2,122`) | — | — | **66.13** ± 0.91 [63.53, 67.42] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L38 | `0ea2d47` |
| **`ET18` Dedup Random** | `dedup_random_70_30` \| `all_66_families` \| `ET18` | `3,546` (`66`, `1,500`) | **54.04** ± 0.53 [52.48, 55.57] | **48.59** ± 0.57 [46.93, 50.16] | **39.12** ± 1.38 [36.43, 40.46] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L47 | `0ea2d47` |
| **`ET18` Dedup Random** | `dedup_random_70_30` \| `matched_dedup_35_fams` \| `ET18` | `3,154` (`35`, `1,406`) | **54.76** ± 0.53 [53.06, 56.49] | **48.23** ± 0.57 [46.48, 50.04] | **35.52** ± 1.25 [32.75, 37.08] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L48 | `0ea2d47` |
| **`ET18` Temporal Windows** | `temporal_le2016` \| `2017` \| `ET18` | `4,668` (`30`, `317`) | **15.72** ± 7.76 [12.06, 21.04] | **-1.38** ± 4.18 [-3.99, 2.50] | **12.80** ± 1.59 [9.78, 16.95] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L2 | `0ea2d47` |
| **`ET18` Temporal Windows** | `temporal_le2016` \| `2018` \| `ET18` | `3,797` (`36`, `196`) | **44.12** ± 4.69 [38.57, 49.10] | **35.47** ± 4.94 [25.56, 42.81] | **26.20** ± 0.94 [20.84, 30.44] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L7 | `0ea2d47` |
| **`ET18` Temporal Windows** | `temporal_le2016` \| `2018_excl_6_15_2018` \| `ET18` | `3,216` (`27`, `195`) | **41.90** ± 5.55 [37.70, 46.60] | **30.38** ± 5.85 [24.26, 36.72] | **21.16**† ± 1.23 [20.45, 26.56] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L17 | `0ea2d47` |
| **`ET18` Temporal Windows** | `temporal_le2016` \| `2019-2020` \| `ET18` | `456` (`14`, `102`) | **20.90** ± 3.64 [12.99, 28.91] | **15.95** ± 3.75 [9.26, 22.00] | **14.48** ± 3.11 [11.96, 19.60] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L12 | `0ea2d47` |
| **`ET18` Temporal Pooled** | `temporal_le2016` \| `POOLED_2017_2020` \| `ET18` *(canonical CI)* | `8,921` (`38`, `615`) | **28.07** ± 3.76 [22.88, 33.58] | **14.60** ± 2.62 [7.20, 22.93] | **21.56** ± 0.76 [14.73, 24.48] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L22 | `0ea2d47` |
| **`ET18` Dedup Temporal** | `dedup_temporal_le2016` \| `POOLED_2017_2020` \| `ET18` *(canonical CI)* | `1,337` (`35`, `438`) | **26.41** ± 1.90 [22.01, 30.43] | **14.05** ± 2.03 [11.33, 16.75] | **7.58**† ± 0.63 [7.03, 11.11] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L57 | `0ea2d47` |
| **`ET500` Reference (All-172)** | `ET18_all172` (`18` trees, no RFECV, `POOLED_2017_2020`) — **do not cite alone** (seed spread `25.0–68.2%`; cite beside `ET500_all172`) | `8,921` (`38`, `615`) | **34.64** ± 14.34 [30.99, 38.32] | **21.08** ± 13.62 [14.47, 28.05] | **22.37** ± 1.66 [15.23, 25.19] | [et18_vs_et500.csv](../results/tables/et18_vs_et500.csv) L2 | `d98b7b0` |
| **`ET500` Reference (All-172)** | **`ET500_all172`** (`500` trees, no RFECV, `POOLED_2017_2020`) | `8,921` (`38`, `615`) | **30.11** ± 0.99 [24.21, 36.24] | **14.81** ± 1.06 [6.05, 24.05] | **23.73** ± 0.24 [16.01, 26.49] | [et18_vs_et500.csv](../results/tables/et18_vs_et500.csv) L3 | `d98b7b0` |
| **Dedup Ladder (Step 1)** | `1_dedup_random_matched_35` \| `ET18` | `3,154` (`35`, `1,406`) | **54.76** ± 0.53 [53.06, 56.49] | **48.23** ± 0.57 [46.48, 50.04] | **35.52** ± 1.25 [32.75, 37.08] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L48; [dedup_decomposition_ladder.csv](../results/tables/dedup_decomposition_ladder.csv) L2 | `0ea2d47` / `d98b7b0` |
| **Dedup Ladder (Step 2)** | `2_dedup_row_shuffled` (`dedup_shuffled` \| `all`) \| `ET18` *(drop `-12.95` pts)* | `1,337` (`35`, `768.8`) | **41.81** ± 0.78 [39.21, 44.51] | **33.54** ± 0.75 [30.83, 36.45] | **24.13**† ± 1.93 [23.06, 27.46] | [family_matched_control_summary.csv](../results/tables/family_matched_control_summary.csv) L7; [dedup_decomposition_ladder.csv](../results/tables/dedup_decomposition_ladder.csv) L3 | `dfc2c04` / `d98b7b0` |
| **Dedup Ladder (Step 3)** | `3_dedup_date_grouped_shuffled` \| `all` \| `ET18` *(shift `+2.29` pts)* | `1,323.7` (`35`, `523.9`) | **44.10** ± 1.35 [41.54, 46.56] | **34.53** ± 1.53 [31.84, 37.04] | **20.50**† ± 1.16 [19.42, 23.95] | [date_grouped_control_summary.csv](../results/tables/date_grouped_control_summary.csv) L4; [dedup_decomposition_ladder.csv](../results/tables/dedup_decomposition_ladder.csv) L4 | `d98b7b0` |
| **Dedup Ladder (Step 4)** | `4_dedup_temporal` \| `all` \| `ET18` *(canonical CI; time-ordered split effect `-17.69` pts)* | `1,337` (`35`, `438`) | **26.41** ± 1.90 [22.01, 30.43] | **14.05** ± 2.03 [11.33, 16.75] | **7.58**† ± 0.63 [7.03, 11.11] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L57; [dedup_decomposition_ladder.csv](../results/tables/dedup_decomposition_ladder.csv) L5 | `0ea2d47` / `d98b7b0` |
| **Paired Control Gap (Dedup)** | `dedup_shuffled_minus_dedup_temporal` \| `all` \| `ET18` | `1,337` (`35`, paired) | **15.40** ± 2.11 [11.76, 18.84] | **19.49** ± 2.30 [16.41, 22.38] | **16.54** ± 2.30 [13.78, 19.01] | [family_matched_control_gaps.csv](../results/tables/family_matched_control_gaps.csv) L4 | `dfc2c04` |
| **Undedup Control (`all`)** | `shuffled` \| `all` \| `ET18` | `8,921` (`38`, `1,620.8`) | **82.48** ± 0.52 [79.49, 85.15] | **75.95** ± 0.66 [73.31, 78.30] | **52.13**† ± 1.53 [51.45, 56.08] | [family_matched_control_summary.csv](../results/tables/family_matched_control_summary.csv) L3 | `dfc2c04` |
| **Undedup Control (`all`)** | `date_grouped_shuffled` \| `all` \| `ET18` | `8,969.5` (`38`, `773.0`) | **66.68** ± 12.60 [63.63, 70.02] | **57.19** ± 13.97 [52.88, 62.07] | **45.89** ± 4.30 [42.99, 48.37] | [date_grouped_control_summary.csv](../results/tables/date_grouped_control_summary.csv) L2 | `d98b7b0` |
| **`6/15/2018` Scenario A (38 fams, incl.)** | `POOLED_2017_2020` \| `ET18` *(canonical CI)* | `8,921` (`38`, `615`) | **28.07** ± 3.76 [22.88, 33.58] | **14.60** ± 2.62 [7.20, 22.93] | **21.56** ± 0.76 [14.73, 24.48] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L22 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L2)* | `0ea2d47` |
| **`6/15/2018` Scenario A (38 fams, incl.)** | `POOLED_2017_2020` \| `ET18_bal` *(canonical CI)* | `8,921` (`38`, `615`) | **35.06** ± 9.64 [31.06, 39.50] | **20.57** ± 8.48 [13.39, 28.74] | **24.44** ± 1.27 [18.01, 27.40] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L23 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L3)* | `0ea2d47` |
| **`6/15/2018` Scenario A (38 fams, incl.)** | `POOLED_2017_2020` \| `RF100` *(canonical CI)* | `8,921` (`38`, `615`) | **29.40** ± 2.56 [23.63, 35.41] | **16.18** ± 3.07 [8.51, 24.38] | **23.64** ± 0.31 [15.74, 26.38] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L24 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L4)* | `0ea2d47` |
| **`6/15/2018` Scenario A (38 fams, incl.)** | `POOLED_2017_2020` \| `LightGBM` *(canonical CI)* | `8,921` (`38`, `615`) | **24.29** ± 2.37 [18.78, 30.00] | **12.37** ± 1.54 [5.49, 20.46] | **23.34** ± 0.88 [14.98, 25.78] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L25 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L5)* | `0ea2d47` |
| **`6/15/2018` Scenario A (38 fams, incl.)** | `POOLED_2017_2020` \| `XGBoost` *(canonical CI)* | `8,921` (`38`, `615`) | **25.65** ± 1.62 [20.24, 31.32] | **12.39** ± 1.75 [4.93, 20.89] | **22.88** ± 0.92 [15.11, 25.25] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L26 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L6)* | `0ea2d47` |
| **`6/15/2018` Scenario B (32 fams, incl.)** | `B_32_non_excl_fams_incl_6_15_2018` \| `ET18` | `8,789` (`32`, `615`) | **27.49** ± 3.81 [22.34, 33.00] | **13.46** ± 2.62 [7.04, 21.13] | **19.87** ± 0.94 [14.83, 23.46] | [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L7 | `d98b7b0` |
| **`6/15/2018` Scenario B (32 fams, incl.)** | `B_32_non_excl_fams_incl_6_15_2018` \| `ET18_bal` | `8,789` (`32`, `615`) | **34.59** ± 9.78 [30.44, 38.59] | **19.48** ± 8.57 [12.92, 26.29] | **23.42** ± 1.45 [17.99, 26.96] | [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L8 | `d98b7b0` |
| **`6/15/2018` Scenario B (32 fams, incl.)** | `B_32_non_excl_fams_incl_6_15_2018` \| `RF100` | `8,789` (`32`, `615`) | **28.84** ± 2.60 [23.26, 34.55] | **15.07** ± 3.14 [8.40, 23.02] | **22.05** ± 0.35 [15.79, 25.48] | [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L9 | `d98b7b0` |
| **`6/15/2018` Scenario B (32 fams, incl.)** | `B_32_non_excl_fams_incl_6_15_2018` \| `LightGBM` | `8,789` (`32`, `615`) | **23.64** ± 2.40 [18.59, 28.81] | **11.24** ± 1.54 [5.39, 18.45] | **22.91** ± 1.19 [14.84, 25.81] | [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L10 | `d98b7b0` |
| **`6/15/2018` Scenario B (32 fams, incl.)** | `B_32_non_excl_fams_incl_6_15_2018` \| `XGBoost` | `8,789` (`32`, `615`) | **25.03** ± 1.65 [19.58, 30.42] | **11.22** ± 1.79 [4.92, 18.64] | **21.70** ± 1.57 [15.13, 24.61] | [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L11 | `d98b7b0` |
| **`6/15/2018` Scenario C (32 fams, excl.)** | `POOLED_2017_2020_excl_6_15_2018` \| `ET18` *(canonical CI)* | `8,340` (`32`, `614`) | **26.10** ± 4.03 [21.76, 30.90] | **10.42** ± 2.64 [6.07, 15.91] | **15.09**† ± 0.83 [14.39, 18.26] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L27 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L12)* | `0ea2d47` |
| **`6/15/2018` Scenario C (32 fams, excl.)** | `POOLED_2017_2020_excl_6_15_2018` \| `ET18_bal` *(canonical CI)* | `8,340` (`32`, `614`) | **33.67** ± 10.32 [29.89, 37.75] | **16.59** ± 8.92 [11.98, 22.12] | **18.75** ± 1.68 [17.44, 22.55] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L28 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L13)* | `0ea2d47` |
| **`6/15/2018` Scenario C (32 fams, excl.)** | `POOLED_2017_2020_excl_6_15_2018` \| `RF100` *(canonical CI)* | `8,340` (`32`, `614`) | **27.52** ± 2.74 [22.41, 33.22] | **12.12** ± 3.39 [7.45, 18.19] | **16.39**† ± 1.07 [15.32, 19.87] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L29 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L14)* | `0ea2d47` |
| **`6/15/2018` Scenario C (32 fams, excl.)** | `POOLED_2017_2020_excl_6_15_2018` \| `LightGBM` *(canonical CI)* | `8,340` (`32`, `614`) | **22.01** ± 2.53 [17.81, 26.42] | **8.22** ± 1.52 [4.57, 12.73] | **17.12** ± 1.60 [14.24, 19.81] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L30 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L15)* | `0ea2d47` |
| **`6/15/2018` Scenario C (32 fams, excl.)** | `POOLED_2017_2020_excl_6_15_2018` \| `XGBoost` *(canonical CI)* | `8,340` (`32`, `614`) | **23.50** ± 1.74 [18.81, 28.50] | **8.05** ± 1.93 [3.96, 13.40] | **15.85** ± 1.40 [14.58, 18.67] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L31 *(and [june15_2018_scenarios.csv](../results/tables/june15_2018_scenarios.csv) L16)* | `0ea2d47` |
| **`SMSreg`-Excluded (Temporal)** | `POOLED_2017_2020_excl_SMSreg` \| `ET18` *(canonical CI)* | `4,335` (`37`, `592`) | **41.37** ± 3.09 [36.35, 45.57] | **32.65** ± 2.94 [25.40, 38.81] | **23.25** ± 1.00 [16.38, 26.29] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L32 | `0ea2d47` |
| **`SMSreg`-Excluded (Temporal)** | `POOLED_2017_2020_excl_SMSreg` \| `ET18_bal` | `4,335` (`37`, `592`) | **41.67** ± 3.09 [36.35, 45.97] | **33.86** ± 2.69 [26.43, 39.67] | **25.46** ± 0.83 [18.73, 28.66] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L33 | `0ea2d47` |
| **`SMSreg`-Excluded (Temporal)** | `POOLED_2017_2020_excl_SMSreg` \| `RF100` | `4,335` (`37`, `592`) | **44.11** ± 3.54 [39.21, 48.01] | **35.50** ± 3.43 [28.41, 41.06] | **24.93** ± 0.39 [17.08, 28.06] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L34 | `0ea2d47` |
| **`SMSreg`-Excluded (Temporal)** | `POOLED_2017_2020_excl_SMSreg` \| `LightGBM` | `4,335` (`37`, `592`) | **36.71** ± 2.99 [30.81, 42.34] | **28.66** ± 2.62 [21.27, 35.93] | **24.64** ± 0.91 [15.76, 27.31] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L35 | `0ea2d47` |
| **`SMSreg`-Excluded (Temporal)** | `POOLED_2017_2020_excl_SMSreg` \| `XGBoost` | `4,335` (`37`, `592`) | **39.78** ± 2.29 [33.63, 44.58] | **31.42** ± 2.10 [23.57, 37.74] | **24.33** ± 0.93 [16.49, 27.11] | [metrics_summary.csv](../results/tables/metrics_summary.csv) L36 | `0ea2d47` |
| **`SMSreg`-Excluded (Controls & Ref)** | `shuffled` \| `excl_SMSreg` \| `ET18` | `4,335` (`37`, `1,472.1`) | **79.52** ± 0.40 [76.96, 81.76] | **75.52** ± 0.47 [72.62, 78.27] | **53.72**† ± 1.64 [52.78, 57.80] | [family_matched_control_summary.csv](../results/tables/family_matched_control_summary.csv) L5 | `dfc2c04` |
| **`SMSreg`-Excluded (Controls & Ref)** | `date_grouped_shuffled` \| `excl_SMSreg` \| `ET18` | `4,383.5` (`37`, `741.1`) | **74.86** ± 1.66 [71.58, 77.66] | **69.75** ± 2.00 [66.07, 73.00] | **47.21** ± 4.61 [44.14, 49.73] | [date_grouped_control_summary.csv](../results/tables/date_grouped_control_summary.csv) L3 | `d98b7b0` |
| **`SMSreg`-Excluded (Controls & Ref)** | `dedup_shuffled` \| `excl_SMSreg` \| `ET18` | `972` (`34`, `629.2`) | **41.41** ± 0.92 [38.58, 44.55] | **32.98** ± 0.85 [29.86, 36.38] | **24.64** ± 2.25 [23.34, 28.03] | [family_matched_control_summary.csv](../results/tables/family_matched_control_summary.csv) L9 | `dfc2c04` |
| **`SMSreg`-Excluded (Controls & Ref)** | `dedup_date_grouped_shuffled` \| `excl_SMSreg` \| `ET18` | `958.7` (`34`, `477.6`) | **43.90** ± 1.26 [41.31, 46.46] | **34.84** ± 1.31 [32.18, 37.31] | **20.96** ± 1.43 [19.71, 24.44] | [date_grouped_control_summary.csv](../results/tables/date_grouped_control_summary.csv) L5 | `d98b7b0` |
| **`SMSreg`-Excluded (Controls & Ref)** | `dedup_temporal` \| `excl_SMSreg` \| `ET18` | `972` (`34`, `401`) | **21.02** ± 2.59 [16.86, 24.70] | **11.30** ± 2.67 [8.11, 14.19] | **6.95**† ± 0.60 [6.23, 10.52] | [family_matched_control_summary.csv](../results/tables/family_matched_control_summary.csv) L8 | `dfc2c04` |
| **`SMSreg`-Excluded (Controls & Ref)** | Paired gap `dedup_shuffled - dedup_temporal` \| `excl_SMSreg` | `972` (`34`, paired) | **20.39** ± 2.70 [16.51, 23.82] | **21.68** ± 2.70 [17.87, 25.43] | **17.69** ± 2.53 [14.86, 20.28] | [family_matched_control_gaps.csv](../results/tables/family_matched_control_gaps.csv) L5 | `dfc2c04` |
| **`SMSreg`-Excluded (Controls & Ref)** | `ET18_all172` \| `excl_SMSreg` | `4,335` (`37`, `592`) | **42.18** ± 2.82 [36.93, 46.53] | — | — | [et18_vs_et500.csv](../results/tables/et18_vs_et500.csv) L2 | `d98b7b0` |
| **`SMSreg`-Excluded (Controls & Ref)** | **`ET500_all172`** \| `excl_SMSreg` | `4,335` (`37`, `592`) | **40.91** ± 1.26 [35.40, 45.91] | — | — | [et18_vs_et500.csv](../results/tables/et18_vs_et500.csv) L3 | `d98b7b0` |
| **Sensitivity: Keep `'2/29/2008'`** | `temporal_le2016` \| `POOLED_2017_2020` \| `ET18` | `8,975` (`39`, `616`) | **32.28** ± 9.92 [27.88, 36.76] | **18.11** ± 9.13 [11.14, 25.86] | **21.90** ± 1.16 [15.08, 24.82] | [feb29_2008_sensitivity.csv](../results/tables/feb29_2008_sensitivity.csv) L2 | `ef52bca` |
| **Sensitivity: Keep `'2/29/2008'`** | `temporal_le2016` \| `POOLED_2017_2020_excl_SMSreg` \| `ET18` | `4,389` (`38`, `594`) | **39.85** ± 3.11 [34.75, 44.35] | **30.97** ± 3.11 [23.77, 37.45] | **23.49** ± 0.99 [16.68, 26.35] | [feb29_2008_sensitivity.csv](../results/tables/feb29_2008_sensitivity.csv) L3 | `ef52bca` |
| **Sensitivity: Keep `'2/29/2008'`** | `dedup_random_70_30` \| `matched_dedup_36_fams` \| `ET18` | `3,225` (`36`, `1,406`) | **54.47** ± 0.70 [52.66, 55.97] | **48.05** ± 0.78 [46.27, 49.63] | **35.54** ± 1.63 [32.91, 36.83] | [feb29_2008_sensitivity.csv](../results/tables/feb29_2008_sensitivity.csv) L7 | `ef52bca` |
| **Sensitivity: Keep `'2/29/2008'`** | `dedup_temporal_le2016` \| `POOLED_2017_2020` \| `ET18` | `1,356` (`36`, `440`) | **26.67** ± 1.83 [22.21, 30.66] | **14.57** ± 1.84 [11.79, 17.21] | **8.29**† ± 0.57 [7.49, 11.84] | [feb29_2008_sensitivity.csv](../results/tables/feb29_2008_sensitivity.csv) L8 | `ef52bca` |

> **† Upward Macro-F1 CI bias:** Percentile bootstrap Macro-F1 CIs are biased upward when rare `0%`-F1 classes drop out of a resample; † marks every Macro-F1 value whose point estimate sits in the bottom quarter (`< 25%`) of its 95% CI (in [`metrics_summary.csv`](../results/tables/metrics_summary.csv), `2018_excl_6_15_2018` rows L18 `ET18_bal`, L19 `RF100`, and L21 `XGBoost`, omitted from this table, share this bias).

---

## Companion Accounting Identities

- **Random-vs-temporal decomposition ([accuracy_decomposition.csv](../results/tables/accuracy_decomposition.csv) L6 & L9, commit `df2694a`):** For `ET18`, $Acc = a_u + s(a_s - a_u)$. In `random_70_30` (`all_67_families`, `n=11,531`): $s = 76.3030\%$, $a_s = 93.4750\%$, $a_u = 56.9765\%$, giving $Acc = 84.8261\%$ (`56.9765 + 0.763030 * 36.4985 = 84.8261`). In `POOLED_2017_2020` (`n=8,921`): $s = 14.5611\%$, $a_s = 61.2009\%$, $a_u = 22.4246\%$, giving $Acc = 28.0708\%$ (`22.4246 + 0.145611 * 38.7763 = 28.0708`). Of the `56.7553`-pt pooled drop (`84.8261 - 28.0708`), **`34.5519` pts** (`60.9%`) come from the unseen-vector accuracy drop ($56.9765 - 22.4246$) and **`22.2034` pts** (`39.1%`) from the reduction in seen-vector lift ($27.8497 - 5.6463$).
- **Headline matched-35 dedup gap:** `54.7622% - 26.4099%` = **`28.35` pts** (`12.95` pts from family-proportion shift [`54.76 -> 41.81`], `+2.29` pts from date-grouped shuffling [`41.81 -> 44.10`], `-17.69` pts from the `time-ordered split effect` [`44.10 -> 26.41`]; net `12.95 - 2.29 + 17.69 = 28.35`).
- **`ET500` vs. `ET18` `SMSreg` prediction count ([et18_vs_et500.csv](../results/tables/et18_vs_et500.csv) L2–L3, commit `d98b7b0`):** Out of `4,586` pooled `SMSreg` test rows, `ET18_all172` predicts **`1,262.2 ± 1,240.8`** (`1,729.7` predicted total) vs. `ET500_all172` **`912.7 ± 75.8`** (`1,619.8` predicted total) — a `14.5×` accuracy-SD and `16.4×` `SMSreg`-count-SD reduction.
- **`'2/29/2008'` sensitivity matched-dedup gap ([feb29_2008_sensitivity.csv](../results/tables/feb29_2008_sensitivity.csv) L7–L8, commit `ef52bca`):** `54.4651% - 26.6740%` = **`27.79` pts** (vs. **`28.35` pts** main).

---

## Fast-Track Results (10-seed, `benchmark.py --mode fast`)

Generated on filtered KronoDroid (`38,434` samples, `67` families; seeds `42–51`; **`1,416.58 s` / `23.61 min`** total across all 5 regimes incl. `XGB_u_exact_b64`). Sources: [fast_metrics_summary.csv](../results/tables/fast_metrics_summary.csv), [fast_timing_log.csv](../results/tables/fast_timing_log.csv), [fast_vs_baseline_comparison.csv](../results/tables/fast_vs_baseline_comparison.csv), and [fast_speed_vs_accuracy.png](../results/figures/fast_speed_vs_accuracy.png).

### Pooled Temporal (`POOLED_2017_2020`, `n=8,921`; `excl_SMSreg`, `n=4,335`)

| Model | Baseline Ref | Pooled Acc (%) | Δ Acc | Macro-F1 (%) | Δ MF1 | Excl. `SMSreg` (%) | Δ Excl. | `s/seed` | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ET200_u_exact_172` | `ET18` | 29.10 | +1.03 | 23.22 | +1.65 | 41.05 | -0.33 | 2.64 | **68.83×** |
| `ET200_u_p05_sel_mdi` | `ET18` | **29.95** | +1.88 | 23.27 | +1.71 | 40.88 | -0.49 | 3.94 | **46.14×** |
| `ET200_u_tfidf` | `ET18` | 27.62 | -0.45 | 22.08 | +0.52 | **46.32** | **+4.95** | 3.01 | **60.37×** |
| `RF200_u_p05_tfidf` | `RF100` | 27.35 | -2.05 | 22.83 | -0.81 | 45.50 | +1.39 | 2.87 | **63.35×** |
| `KNN5_cos_perms_u` | `ET18` | 22.73 | -5.34 | 19.69 | -1.87 | 35.29 | -6.08 | **0.21** | **868.27×** |
| `XGB_u_exact_b64` | `XGBoost` | 27.88 | **+2.23** | 23.17 | +0.30 | 36.45 | -3.34 | 18.48 | 9.83× |
| **`FastDriftBlend`** | `RF100` | 27.61 | -1.79 | **26.17** | **+2.53** | 45.60 | +1.49 | 28.54¹ | **6.37×** |

¹ *End-to-end member runtime sum (`temporal_le2016` baseline reference: `181.75 s/seed`; excl. `XGB`, fast suite = `12.67 s/seed` / **`14.35×`**).*

### Other Regimes (10-seed Mean)

| Regime / Slice | `n_test` | `ET200_u_exact_172` | `ET200_u_p05_sel_mdi` | `XGB_u_exact_b64` | `FastDriftBlend` |
|---|---:|---:|---:|---:|---:|
| `random_70_30` (`all_67_families`) | `11,531` | 85.16% (MF1 67.37%) | 85.13% (MF1 67.39%) | 84.80% (MF1 66.93%) | **85.37%** (MF1 **67.78%**) |
| `dedup_random_70_30` (`all_66_families`) | `3,546` | 55.32% (MF1 40.58%) | 55.30% (MF1 40.45%) | **56.13%** (MF1 37.97%) | 55.96% (MF1 40.43%) |
| `dedup_temporal_le2016` (`POOLED_2017_2020`) | `1,337` | 29.69% (MF1 8.34%) | 29.16% (MF1 8.13%) | 26.55% (MF1 7.10%) | **30.10%** (MF1 **8.43%**) |
| `non_generic_63` (`POOLED_2017_2020`) | `5,843` | 89.05% (MF1 30.79%) | 88.86% (MF1 30.35%) | 82.01% (MF1 28.94%) | **89.39%** (MF1 29.83%) |
| `non_generic_63` (`excl_SMSreg`) | `1,257` | 57.63% (MF1 29.59%) | 57.28% (MF1 29.13%) | 57.20% (MF1 29.95%) | **57.99%** (MF1 28.52%) |

---

## Extended-Track Results (Seed 42, `extended_models.py`)

Single-seed (`--seeds 42`, `4,195.66 s` / `~70 min`) evaluation; between-seed `*_std` columns are `NaN`. Sources: [extended_metrics_summary.csv](../results/tables/extended_metrics_summary.csv), [extended_rejection_aut.csv](../results/tables/extended_rejection_aut.csv), [extended_model_comparison.png](../results/figures/extended_model_comparison.png), and [extended_calibration_rejection_aut.png](../results/figures/extended_calibration_rejection_aut.png).

### Selected Temporal & Ablation Highlights (`POOLED_2017_2020`)

| Model / Variant | Regime | Pooled Acc (%) | Macro-F1 (%) | Excl. `SMSreg` (%) | Notes |
|---|---|---:|---:|---:|---|
| **`ET500_invdup_veclbl_p05`** | `temporal_le2016` | **32.51** | 23.00 | **45.12** | Top-3 **82.23%**, Top-5 **86.03%** (vs. `15.85%`/`32.97%` prior); AUT `36.11%` eq-span / `32.51%` sample-wt (`38.90%` / `45.12%` excl. `SMSreg`) |
| `ET500_recency` | `temporal_le2016` | 30.49 | 24.23 | 44.59 | Floored temporal recency weighting |
| `XGBoost_invdup_veclbl_p10` | `temporal_le2016` | 25.55 | **26.64** | 31.90 | Highest pooled Macro-F1 in extended suite |
| `RF500_tuned` | `dedup_temporal_le2016` / `non_generic_63` | **31.79** / **90.02** | 8.06 / 31.90 | — / 58.15 | Pooled `temporal_le2016`: `28.18%` (`41.57%` excl. `SMSreg`) |
| `ET500_reg` | `dedup_temporal_le2016` / `non_generic_63` | 31.71 / 87.20 | 8.01 / 26.53 | — / 55.29 | Regularized `ExtraTrees(500)` |
| `LightGBM_invdup_vec_p10` | `temporal_le2016` | 2.02 | 2.30 | 3.97 | Collapse: fractional weights starve `min_child_weight` |
| `LightGBM_invdup_veclbl_p10` | `temporal_le2016` | 13.17 | 2.27 | 27.11 | Collapse: fractional weights starve `min_child_weight` |

### Calibration (ECE) & Selective Prediction (AURC)

- **ECE (`POOLED_2017_2020`, lower is better):**
  - `ET500_all172`: `0.193` (Uncalibrated) → **`0.148`** (`OOF_Sigmoid_CV3`); `0.221` (`TemperatureScaling_2016`).
  - `LightGBM_tuned`: `0.515` → **`0.144`** (`TemperatureScaling_2016`).
  - `XGBoost_tuned`: `0.419` → **`0.110`** (`TemperatureScaling_2016`).
- **Risk-Coverage / AURC (`ET500_all172`):**
  - `POOLED_2017_2020`: `AURC` `0.550` (Uncalibrated) → **`0.518`** (`TemperatureScaling_2016`), reaching **`54.55%`** retained accuracy at `40.0%` coverage (vs. `29.51%` at `100%`).
  - `POOLED_2017_2020_excl_SMSreg`: Uncalibrated `AURC = 0.401`, reaching **`64.32%`** retained accuracy at `40.7%` coverage (vs. `38.71%` at `100%`).

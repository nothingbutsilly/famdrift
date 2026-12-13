# Results & Repository File Inventory

Complete inventory of all files in `famdrift` (`results/`, `results/audits/`, `results/legacy/`, `docs/`, `scripts/`, `data/`, and root).

- **Naming note:** `round2` and `round3` in filenames (e.g., [round2_item2_item6_audit.txt](round2_item2_item6_audit.txt), [round3_et500_vs_et18.csv](round3_et500_vs_et18.csv), [round3_615_scenarios.csv](round3_615_scenarios.csv), [run_round2_diagnostics.py](../scripts/run_round2_diagnostics.py), [run_round3_experiments.py](../scripts/run_round3_experiments.py)) are chronological review-round labels (`round2` = verification & audit pass; `round3` = `ET500`, date-grouped control, and `'6/15/2018'` scenarios), **not** cross-validation fold or dataset split indices.
- **Full-resolution generated figures (main pipeline):** [fig_accuracy_by_window.png](fig_accuracy_by_window.png), [fig_macro_f1_by_window.png](fig_macro_f1_by_window.png), [fig_decomposition.png](fig_decomposition.png), and [fig_rfecv_curves_seed42.png](fig_rfecv_curves_seed42.png) (full-resolution 300-DPI outputs from [`scripts/run_all.py`](../scripts/run_all.py); compact README panels live under [`docs/figures/`](../docs/figures)).

---

## Results Directory (`results/`, `results/audits/`, `results/legacy/`)

| File | What It Is | Producing Script / Source | Status |
|---|---|---|---|
| [INDEX.md](INDEX.md) | This complete file inventory and status table | Manual index (`run_08`) | documentation |
| [README_results.txt](README_results.txt) | Plain-text summary inventory of `results/` | [`scripts/run_all.py`](../scripts/run_all.py) L1176 (+ `14369d2` edit) | documentation |
| [metrics_summary.csv](metrics_summary.csv) | Canonical 10-seed Acc, Kappa, WF1, MF1, oracle/maj baselines & date CIs | [`scripts/run_all.py`](../scripts/run_all.py) L838 | **canonical** |
| [decomposition_et18.csv](decomposition_et18.csv) | Exact `Acc = a_u + s(a_s - a_u)` decomposition for `ET18` | [`scripts/run_all.py`](../scripts/run_all.py) L845 | **canonical** |
| [round3_et500_vs_et18.csv](round3_et500_vs_et18.csv) | All-172 no-RFECV reference: `ET18_all172` vs. `ET500_all172` | [`scripts/run_round3_experiments.py`](../scripts/run_round3_experiments.py) L215 | **canonical** |
| [round3_615_scenarios.csv](round3_615_scenarios.csv) | `'6/15/2018'` three-scenario decomposition across all 5 models | [`scripts/run_round3_experiments.py`](../scripts/run_round3_experiments.py) L291 | **canonical** |
| [date_grouped_ladder.csv](date_grouped_ladder.csv) | Four-step matched-35 dedup ladder (`54.76 -> 41.81 -> 44.10 -> 26.41`) | [`scripts/run_round3_experiments.py`](../scripts/run_round3_experiments.py) L491 | **canonical** |
| [date_grouped_control_summary.csv](date_grouped_control_summary.csv) | 10-seed summary for `date_grouped_shuffled` (`full` & `dedup`) | [`scripts/run_round3_experiments.py`](../scripts/run_round3_experiments.py) L458 | **canonical** |
| [family_matched_control_summary.csv](family_matched_control_summary.csv) | Unified 10-seed family-matched shuffle vs. temporal summary | [`scripts/run_family_matched_control.py`](../scripts/run_family_matched_control.py) L282 | **canonical** |
| [family_matched_control_gaps.csv](family_matched_control_gaps.csv) | Paired date-clustered bootstrap CIs on shuffle-minus-temporal gaps | [`scripts/run_family_matched_control.py`](../scripts/run_family_matched_control.py) L283 | **canonical** |
| [sensitivity_keep_2_29_2008.csv](sensitivity_keep_2_29_2008.csv) | 10-seed `ET18` sensitivity check keeping `'2/29/2008'` rows | [`scripts/run_229_sensitivity.py`](../scripts/run_229_sensitivity.py) L319 | **canonical** |
| [per_family_temporal_vs_random.csv](per_family_temporal_vs_random.csv) | Per-family recall, precision, unique vectors & overlap (`>=30` test rows) | [`scripts/run_all.py`](../scripts/run_all.py) L899 | diagnostic |
| [top3_family_share.csv](top3_family_share.csv) | Top-3 families, share %, unique vectors/pairs per window | [`scripts/run_all.py`](../scripts/run_all.py) L329 | diagnostic |
| [dedup_family_counts.csv](dedup_family_counts.csv) | Per-family counts before and after `(172-vec, MalFamily)` dedup | [`scripts/run_all.py`](../scripts/run_all.py) L270 | diagnostic |
| [rfecv_curve_seed42.csv](rfecv_curve_seed42.csv) | Seed-42 RFECV 3-fold CV accuracy vs. feature count (CSV) | [`scripts/run_all.py`](../scripts/run_all.py) L903 | diagnostic |
| [rfecv_curve_seed42.txt](rfecv_curve_seed42.txt) | Seed-42 RFECV 3-fold CV accuracy vs. feature count (text) | [`scripts/run_all.py`](../scripts/run_all.py) L912 | diagnostic |
| [family_matched_control_runs.csv](family_matched_control_runs.csv) | Per-seed runs (`42–51`) for family-matched control | [`scripts/run_family_matched_control.py`](../scripts/run_family_matched_control.py) L209 | diagnostic |
| [family_matched_control_per_family.csv](family_matched_control_per_family.csv) | Per-family recall across control arms | [`scripts/run_family_matched_control.py`](../scripts/run_family_matched_control.py) L285 | diagnostic |
| [date_grouped_control_runs.csv](date_grouped_control_runs.csv) | Per-seed runs (`42–51`) for date-grouped shuffle control | [`scripts/run_round3_experiments.py`](../scripts/run_round3_experiments.py) L456 | diagnostic |
| [date_grouped_control_target_vs_achieved.csv](date_grouped_control_target_vs_achieved.csv) | Per-family target vs. achieved test counts in date-grouped solver | [`scripts/run_round3_experiments.py`](../scripts/run_round3_experiments.py) L460 | diagnostic |
| [step0_step1_manifest.txt](step0_step1_manifest.txt) | Step 0 top-6 date-cluster audit and Step 1 row-filtering cascade | [`scripts/run_all.py`](../scripts/run_all.py) L235 | diagnostic |
| [kept_families.txt](kept_families.txt) | List of 67 retained families with `<=2016` and total sample counts | [`scripts/step0_step1_prepare.py`](../scripts/step0_step1_prepare.py) L177 | diagnostic |
| [audit_2008_date_clusters.txt](audit_2008_date_clusters.txt) | `'2/29/2008'` reconciliation (`898 -> 859`) and `Earliest == Highest` audit | [`scripts/run_229_sensitivity.py`](../scripts/run_229_sensitivity.py) L148 | diagnostic |
| [sanity_checks_d10_d11.txt](sanity_checks_d10_d11.txt) | Train label-consistency ceiling (`95.89%`) & seed-42 time-CV probe | [`scripts/run_sanity_checks.py`](../scripts/run_sanity_checks.py) L126 | diagnostic |
| [round2_item2_item6_audit.txt](round2_item2_item6_audit.txt) | All-172 no-RFECV baseline, seeds 42–46 time-CV & `'6/15/2018'` audit | [`scripts/run_round2_diagnostics.py`](../scripts/run_round2_diagnostics.py) L130 | diagnostic |
| [run_log.txt](run_log.txt) | Environment versions, LightGBM tuning log, train accuracies & runtime | [`scripts/run_all.py`](../scripts/run_all.py) L920 | diagnostic |
| [kronodroid_literature_check.txt](kronodroid_literature_check.txt) | Verbatim dataset/column definitions (Status: thesis extract; PDF pending) | Manual literature note (`e7bee20`) | diagnostic |
| [fig_accuracy_by_window.png](fig_accuracy_by_window.png) | Full-resolution generated figure: accuracy by window (`181,126` B) | [`scripts/run_all.py`](../scripts/run_all.py) L993 | diagnostic |
| [fig_macro_f1_by_window.png](fig_macro_f1_by_window.png) | Full-resolution generated figure: Macro-F1 over present fams (`210,283` B) | [`scripts/run_all.py`](../scripts/run_all.py) L1033 | diagnostic |
| [fig_decomposition.png](fig_decomposition.png) | Full-resolution generated figure: `Acc = a_u + s(a_s - a_u)` (`246,561` B) | [`scripts/run_all.py`](../scripts/run_all.py) L1092 | diagnostic |
| [fig_rfecv_curves_seed42.png](fig_rfecv_curves_seed42.png) | Full-resolution generated figure: seed-42 RFECV curves (`211,072` B) | [`scripts/run_all.py`](../scripts/run_all.py) L1149 | diagnostic |
| [audits/kronodroid_columns_raw.txt](audits/kronodroid_columns_raw.txt) | Raw schema, dtypes, and nulls for KronoDroid emulator & real_device | [`scripts/inspect_kronodroid.py`](../scripts/inspect_kronodroid.py) L76 | diagnostic |
| [audits/real_device_audit.txt](audits/real_device_audit.txt) | Raw date-string, intent-filter, and per-year family audit | [`scripts/audit_real_device.py`](../scripts/audit_real_device.py) L192 | diagnostic |
| [legacy/LEGACY.md](legacy/LEGACY.md) | Do-not-cite notice explaining superseded 5-seed / row-CI / LightGBM logs | Manual legacy notice (`14369d2`, updated `run_08`) | legacy |
| [legacy/model_comparison_cutoff_2016.txt](legacy/model_comparison_cutoff_2016.txt) | Early 5-seed 5-model log with row-level CIs and pre-fix LightGBM | [`scripts/run_model_comparison.py`](../scripts/run_model_comparison.py) L504 | **legacy (do not cite)** |
| [legacy/per_family_temporal_vs_random.txt](legacy/per_family_temporal_vs_random.txt) | Early 5-seed per-family recall log with pre-fix LightGBM | [`scripts/run_model_comparison.py`](../scripts/run_model_comparison.py) L499 | **legacy (do not cite)** |
| [legacy/dedup_family_counts.txt](legacy/dedup_family_counts.txt) | Early dedup count text log superseded by [dedup_family_counts.csv](dedup_family_counts.csv) | [`scripts/run_model_comparison.py`](../scripts/run_model_comparison.py) L408 | **legacy (do not cite)** |
| [legacy/random_baseline.txt](legacy/random_baseline.txt) | Early 5-seed stratified 70/30 baseline log | [`scripts/run_random_baseline.py`](../scripts/run_random_baseline.py) L267 | **legacy (do not cite)** |
| [legacy/per_family_baseline.txt](legacy/per_family_baseline.txt) | Early 5-seed per-family baseline table | [`scripts/run_random_baseline.py`](../scripts/run_random_baseline.py) L287 | **legacy (do not cite)** |
| [legacy/temporal_suite_cutoff_2015.txt](legacy/temporal_suite_cutoff_2015.txt) | Early 5-seed temporal & lookup-only log (`cutoff=2015`) | [`scripts/run_temporal_suite.py`](../scripts/run_temporal_suite.py) L466 | **legacy (do not cite)** |
| [legacy/temporal_suite_cutoff_2016.txt](legacy/temporal_suite_cutoff_2016.txt) | Early 5-seed temporal, lookup-only & `6/15/2018` log (`cutoff=2016`) | [`scripts/run_temporal_suite.py`](../scripts/run_temporal_suite.py) L466 | **legacy (do not cite)** |

---

## Root, Documentation, Figures, Data & Scripts

| File | What It Is | Producing Script / Source | Status |
|---|---|---|---|
| [README.md](../README.md) | Repository overview, key findings, figures, pipeline diagram & quickstart | Manual documentation | documentation |
| [LICENSE](../LICENSE) | MIT license (`Copyright (c) 2026 nothingbutsilly`) | Manual legal file | config |
| [CITATION.cff](../CITATION.cff) | Citation File Format (`famdrift`, `v1.1.0`, `nothingbutsilly`) | Manual citation metadata | documentation |
| [.gitignore](../.gitignore) | Ignores `.venv/`, `data/*` (except `data/README.md`), `__pycache__/` | Manual git config | config |
| [requirements.txt](../requirements.txt) | Direct top-level Python package requirements | Manual dependency list | config |
| [requirements-lock.txt](../requirements-lock.txt) | Exact pinned Python `3.12` environment lockfile (`20` packages) | `uv pip freeze` | config |
| [data/README.md](../data/README.md) | Instructions to clone KronoDroid (no data redistributed) | Manual documentation | documentation |
| [docs/FINAL_NUMBERS.md](../docs/FINAL_NUMBERS.md) | Canonical lookup table of every citable metric, CI & commit hash | Manual canonical reference | **canonical** |
| [docs/LIMITATIONS.md](../docs/LIMITATIONS.md) | Verbatim Scope & Limitations caveats and literature extract status | Manual documentation | documentation |
| [docs/METHODS.md](../docs/METHODS.md) | Full filtering cascade, 172 features, splits, models, CIs & identity | Manual documentation | documentation |
| [docs/GLOSSARY.md](../docs/GLOSSARY.md) | Definitions of `matched-35`, `a_u`, `s`, `ET500`, `†` & `time-ordered split effect` | Manual documentation | documentation |
| [docs/REPRODUCING.md](../docs/REPRODUCING.md) | Windows/Linux/macOS setup commands and logged script runtimes | Manual documentation | documentation |
| [docs/figures/fig1_et18_regimes.png](../docs/figures/fig1_et18_regimes.png) | README Fig. 1: `ET18` accuracy across regimes with 95% date CIs | [`scripts/make_readme_figures.py`](../scripts/make_readme_figures.py) | documentation |
| [docs/figures/fig2_dedup_ladder.png](../docs/figures/fig2_dedup_ladder.png) | README Fig. 2: 4-step matched-35 dedup ladder with CIs | [`scripts/make_readme_figures.py`](../scripts/make_readme_figures.py) | documentation |
| [docs/figures/fig3_et18_vs_et500_variance.png](../docs/figures/fig3_et18_vs_et500_variance.png) | README Fig. 3: `ET18_all172` vs. `ET500_all172` mean ± SD & CIs | [`scripts/make_readme_figures.py`](../scripts/make_readme_figures.py) | documentation |
| [docs/figures/fig4_june15_scenarios.png](../docs/figures/fig4_june15_scenarios.png) | README Fig. 4: `'6/15/2018'` Scenarios A/B/C on `ET18` | [`scripts/make_readme_figures.py`](../scripts/make_readme_figures.py) | documentation |
| [docs/figures/fig5_top3_family_share.png](../docs/figures/fig5_top3_family_share.png) | README Fig. 5: Top-3 family share shift (`SMSreg`/`Malap`/`Agent`) | [`scripts/make_readme_figures.py`](../scripts/make_readme_figures.py) | documentation |
| [scripts/run_all.py](../scripts/run_all.py) | Primary 10-seed benchmark, CIs, decomposition & full-res PNGs | Hand-authored script | **canonical code** |
| [scripts/step0_step1_prepare.py](../scripts/step0_step1_prepare.py) | Shared filtering cascade (`41,382 -> 38,434`) & Step 0 date-cluster audit | Hand-authored script | **canonical code** |
| [scripts/run_family_matched_control.py](../scripts/run_family_matched_control.py) | Unified 10-seed family-matched shuffle control & paired gap CIs | Hand-authored script | **canonical code** |
| [scripts/run_229_sensitivity.py](../scripts/run_229_sensitivity.py) | `'2/29/2008'` audit & 10-seed `ET18` sensitivity evaluation | Hand-authored script | **canonical code** |
| [scripts/run_sanity_checks.py](../scripts/run_sanity_checks.py) | Train label-consistency ceiling & seed-42 RFECV inner-CV probe | Hand-authored script | diagnostic code |
| [scripts/run_round2_diagnostics.py](../scripts/run_round2_diagnostics.py) | All-172 no-RFECV baseline, seeds 42–46 time-CV & `'6/15/2018'` audit | Hand-authored script | diagnostic code |
| [scripts/run_round3_experiments.py](../scripts/run_round3_experiments.py) | `ET500` vs `ET18`, date-grouped control & ladder, `'6/15/2018'` scenarios | Hand-authored script | **canonical code** |
| [scripts/inspect_kronodroid.py](../scripts/inspect_kronodroid.py) | Raw zip schema, dtype & null audit (`emulator` vs. `real_device`) | Hand-authored script | diagnostic code |
| [scripts/audit_real_device.py](../scripts/audit_real_device.py) | Raw date-string, intent-filter & per-year family audit | Hand-authored script | diagnostic code |
| [scripts/diagnose_kronodroid.py](../scripts/diagnose_kronodroid.py) | Schema consistency, SHA-256 dedup & date distribution stdout audit | Hand-authored script | diagnostic code |
| [scripts/make_readme_figures.py](../scripts/make_readme_figures.py) | CSV-only generator for compact `docs/figures/*.png` summary charts | Hand-authored script | documentation code |
| [scripts/run_model_comparison.py](../scripts/run_model_comparison.py) | Early 5-seed, row-level CI, pre-fix LightGBM prototype | Hand-authored script | **legacy** |
| [scripts/run_random_baseline.py](../scripts/run_random_baseline.py) | Early 5-seed random 70/30 baseline script | Hand-authored script | **legacy** |
| [scripts/run_temporal_suite.py](../scripts/run_temporal_suite.py) | Early 5-seed temporal, lookup & `cutoff=2015` script | Hand-authored script | **legacy** |

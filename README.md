# FAMDrift - Family-Level Android Malware Drift

Reproducible benchmark evaluating how duplicate samples, shifting family priors, anomalous build dates, and tree-sampling variance drive accuracy collapse (`84.8%` to `28.1%`) in an `RFECV` + `ExtraTrees(18)` static Android malware family classifier across chronological KronoDroid splits (`2008–2020`).

This is strictly a pipeline-level study on KronoDroid's pre-extracted static features (`6` manifest totals and `166` binary permissions). Because KronoDroid provides neither API-package features nor raw APKs, these results do not test MAPFam's API-package hypothesis.

## Summary

Across `38,434` filtered KronoDroid real-device samples (`67` families, 10 seeds `42–51`), `ET(18)` accuracy drops from `84.83%` on a stratified 70/30 random split to `28.07%` pooled over `2017–2020`. Under the accuracy identity $Acc = a_u + s(a_s - a_u)$, `60.9%` (`34.55` pts) of that `56.76`-pt gap comes from lower accuracy on unseen feature vectors (`56.98%` to `22.42%`) and `39.1%` (`22.20` pts) from the loss of exact-duplicate training matches.

Controlling for both duplicates and test-family composition (`35` shared families after deduplication) leaves a `28.35`-pt drop (`54.76%` to `26.41%`). Holding per-family train/test counts fixed reduces accuracy by `12.95` pts (`54.76% -> 41.81%`), grouping whole `HighestModDate` clusters *increases* shuffled accuracy by `2.29` pts (`41.81% -> 44.10%`), and the chronological split accounts for the remaining `17.69`-pt drop (`12.95 - 2.29 + 17.69 = 28.35` pts). Without `RFECV` on all `172` features, the 10-seed SD of `ET(18)` pooled accuracy is `14.34` pts (`34.64%`), driven by `SMSreg` prediction swings, compared with `0.99` pts for a `500`-tree ensemble (`ET500_all172`, `30.11%`).

Full metrics and `HighestModDate`-clustered 95% confidence intervals are tabulated in [docs/results.md](docs/results.md) (`†` denotes Macro-F1 estimates falling in the bottom quarter of an upward-biased percentile bootstrap CI):

| Finding | Result | Reference |
|---|---|---|
| Random vs. dedup-matched vs. time-ordered `ET(18)` (`RFECV`) accuracy | `84.83% [83.36, 86.23]` -> `54.76% [53.06, 56.49]` -> `26.41% [22.01, 30.43]` (`28.07 ± 3.76%` pooled) | [Accuracy across splits](docs/figures/accuracy_across_splits.png) |
| Matched-35 deduplicated gap ladder | `54.76%` -> `41.81%` (`-12.95` proportions) -> `44.10%` (`+2.29` dates) -> `26.41%` (`-17.69` time-ordered split) | [Dedup gap decomposition](docs/figures/dedup_gap_decomposition.png) |
| `ET(18)` vs. `ET(500)` tree-sampling noise (all `172` features) | `ET18_all172` `34.64 ± 14.34%` (unstable; cite with `ET500`) vs. `ET500_all172` `30.11 ± 0.99% [24.21, 36.24]` | [ET18 vs. ET500 variance](docs/figures/et18_vs_et500_variance.png) |
| `'6/15/2018'` cluster effect on pooled Macro-F1 (`ET18`) | `21.56%` (`38` fams, incl.) -> `19.87%` (`32` fams, incl.) -> `15.09%`† (`32` fams, excl. `'6/15/2018'`) | [6/15/2018 scenarios](docs/figures/june15_2018_scenarios.png) |
| `SMSreg` concentration in pooled temporal test | `SMSreg` = `51.41%` of pooled test (`70.82%` in `2017`); excl. `SMSreg` `ET18` = `41.37% [36.35, 45.57]` | [Top-3 family shares](docs/figures/top3_family_shares.png) |
| Undeduplicated date-grouped control excluding `SMSreg` (`ET18`) | `79.52% [76.96, 81.76]` (`shuffled`) -> `74.86% [71.58, 77.66]` (`date_grouped`) -> `41.37%` (`temporal`) | [docs/results.md](docs/results.md) |

## Key Figures

![ET18 accuracy across random, deduplicated, SMSreg-excluded, and time-ordered splits](docs/figures/accuracy_across_splits.png)

![Four-step decomposition of the 28.35-point matched-35 deduplicated gap](docs/figures/dedup_gap_decomposition.png)

![Comparison of ET18 and ET500 mean accuracy and standard deviation across 10 seeds on all 172 features](docs/figures/et18_vs_et500_variance.png)

![Effect of the 6/15/2018 date cluster on pooled accuracy and Macro-F1 across 38 and 32 family sets](docs/figures/june15_2018_scenarios.png)

![Top-3 family share shift across training, random 30%, and 2017-2020 temporal windows](docs/figures/top3_family_shares.png)

## Quickstart

Clone this repository and [aleguma/kronodroid](https://github.com/aleguma/kronodroid) into `data/kronodroid` (no datasets or APKs are redistributed; see [data/README.md](data/README.md)). Running [`src/benchmark.py`](src/benchmark.py) (default `--mode baseline`) reproduces the main 5-model baseline tables and figures (`~77` minutes / `4,608.2` s in the pre-optimization logged baseline run; `~3 h 36 min` / `12,981` s for the full baseline suite; see [docs/reproducing.md](docs/reproducing.md)). RFECV disk caching under `results/cache/` (`--cache-rfecv`, default on), vectorized sparse bootstrap in [`src/eval_utils.py`](src/eval_utils.py), and `O(nnz)` date-grouped partitioning in [`src/ablations_and_date_controls.py`](src/ablations_and_date_controls.py) speed up subsequent and cross-script runs. Use `--mode extended` (or [`src/extended_models.py`](src/extended_models.py)) for the extended drift-resilient benchmark, and [`requirements-dev.txt`](requirements-dev.txt) + `pytest` for synthetic unit tests.

**Windows (PowerShell):**
```powershell
git clone https://github.com/shrihxn/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid

# Optional: install dev tools and run fast synthetic unit tests (no KronoDroid zip needed)
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests\ -v

# Baseline audit, data prep, main benchmark, controls/ablations, and summary figures
# (Pass --no-timing-diff on audit/prep/benchmark/probes to omit wall-clock timing diffs)
.venv\Scripts\python.exe src\audit_dataset.py
.venv\Scripts\python.exe src\data_prep.py --no-timing-diff --skip-manifest-write
.venv\Scripts\python.exe src\benchmark.py --mode baseline --no-timing-diff
.venv\Scripts\python.exe src\family_matched_controls.py
.venv\Scripts\python.exe src\feb29_sensitivity.py
.venv\Scripts\python.exe src\label_consistency_probe.py --no-timing-diff
.venv\Scripts\python.exe src\cv_and_batch_diagnostics.py --no-timing-diff
.venv\Scripts\python.exe src\ablations_and_date_controls.py
.venv\Scripts\python.exe src\make_figures.py --mode baseline

# Optional: run fast drift-resilient benchmark & Pareto plot (measured 23.6 min for 10 seeds x 5 regimes incl. XGB)
.venv\Scripts\python.exe src\benchmark.py --mode fast
.venv\Scripts\python.exe src\make_figures.py --mode fast

# Optional: run extended models, calibration, rejection/AURC, Top-k, and AUT + extended figures
.venv\Scripts\python.exe src\benchmark.py --mode extended
.venv\Scripts\python.exe src\make_figures.py --mode extended
```

**Linux / macOS (`bash`):**
```bash
git clone https://github.com/shrihxn/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid

# Optional: synthetic unit tests
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest tests/ -v

for s in audit_dataset.py data_prep.py benchmark.py family_matched_controls.py \
         feb29_sensitivity.py label_consistency_probe.py \
         cv_and_batch_diagnostics.py ablations_and_date_controls.py \
         make_figures.py; do
  .venv/bin/python "src/$s"
done

# Optional: extended benchmark & figures
.venv/bin/python src/benchmark.py --mode extended
.venv/bin/python src/make_figures.py --mode extended
```

## Repository Structure

- [`src/`](src/benchmark.py) — Data preparation ([`data_prep.py`](src/data_prep.py)), raw date/intent audit ([`audit_dataset.py`](src/audit_dataset.py)), shared evaluation & vectorized bootstrap utilities ([`eval_utils.py`](src/eval_utils.py)), main 10-seed baseline runner & CLI ([`benchmark.py`](src/benchmark.py)), fast compressed/MDI/TF-IDF/Cosine-kNN/blend track ([`fast_models.py`](src/fast_models.py)), extended drift-resilient modeling/calibration/AUT suite ([`extended_models.py`](src/extended_models.py)), matched and date-grouped controls ([`family_matched_controls.py`](src/family_matched_controls.py), [`ablations_and_date_controls.py`](src/ablations_and_date_controls.py)), diagnostics and sensitivities ([`feb29_sensitivity.py`](src/feb29_sensitivity.py), [`cv_and_batch_diagnostics.py`](src/cv_and_batch_diagnostics.py), [`label_consistency_probe.py`](src/label_consistency_probe.py)), and figure generation ([`make_figures.py`](src/make_figures.py)).
- `tests/` — Synthetic-data `pytest` unit, fast-model, and schema-regression suite (`34` tests, including [`tests/synthetic_fixtures.py`](tests/synthetic_fixtures.py); run via [`requirements-dev.txt`](requirements-dev.txt)).
- [`docs/`](docs/results.md) — Canonical results ([`results.md`](docs/results.md)), [methodology](docs/methodology.md), [limitations](docs/limitations.md), [reproducing guide](docs/reproducing.md), [glossary](docs/glossary.md), and [summary figures](docs/figures/accuracy_across_splits.png).
- [`results/`](results/README.md) — Result tables under [`tables/`](results/tables/metrics_summary.csv), text diagnostics under [`diagnostics/`](results/diagnostics/filtering_manifest.txt), full-resolution plots under [`figures/`](results/figures/accuracy_by_window.png), and gitignored RFECV disk cache under `results/cache/`.
- [`data/`](data/README.md) — Instructions for obtaining KronoDroid locally (gitignored).

## Caveats

Full details and exact supporting numbers are documented in [docs/limitations.md](docs/limitations.md):

1. **Scope and unequal tuning:** Only static manifest/permission features (`172` columns) are present; `LightGBM` was tuned on train-only CV after default collapse (`29.35%` train accuracy) while tree baselines use default hyperparameters ([methodology](docs/methodology.md)).
2. **Time-ordered split effect vs. pure drift:** The `17.69`-pt deduplicated chronological gap bundles temporal evolution with cross-family vector collisions (`0%` temporal recall for `Robtes`) and sampling shifts ([glossary](docs/glossary.md)).
3. **Tree-sampling noise & CI precedence:** Canonical `RFECV` `ET18` pooled temporal accuracy (`28.07 ± 3.76%`) differs from no-`RFECV` `ET18_all172` (`34.64 ± 14.34%`); `ET18` pooled date CIs exclude between-seed variance (`ET18_all172` `SD = 14.34%`). Report `ET500_all172` (`30.11 ± 0.99%`) alongside `ET18` and use [metrics_summary.csv](results/tables/metrics_summary.csv) CIs wherever multiple `BOOT_SEED` offsets exist ([results](docs/results.md)).
4. **Macro-F1 CI bias & date clusters:** Dropping rare `0%`-F1 families inside sparse bootstrap draws biases percentile Macro-F1 CIs upward (`†` rows); excluding `'2/29/2008'` shifts pooled accuracy (`32.28%` vs. `28.07%`), and `'6/15/2018'` lifts pooled Macro-F1 from `15.09%`† to `21.56%` ([limitations](docs/limitations.md)).
5. **KronoDroid reference status:** Timestamp and labeling definitions in [kronodroid_definitions.txt](results/diagnostics/kronodroid_definitions.txt) are quoted from a thesis extract; journal PDF verification is pending.

## Citation & License

- **License:** MIT ([LICENSE](LICENSE), `Copyright (c) 2026 shrihxn`).
- **Citation:** Metadata provided in [CITATION.cff](CITATION.cff).
- **Release policy:** Only the latest GitHub release and its single git tag are retained (see [docs/reproducing.md](docs/reproducing.md#5-release--tag-policy)).
- **Acknowledgements:** Built on the **KronoDroid** dataset (Guerra-Manzanares et al., *Computers & Security* 110, 2021; [`aleguma/kronodroid`](https://github.com/aleguma/kronodroid)), evaluating the static classification structure of **MAPFam** (Kumar et al., IEEE SIN 2021), and motivated by **TESSERACT** (Pendlebury et al., USENIX Security 2019; its operational constraints and AUT metric are not part of the baseline benchmark, while TESSERACT-style window-weighted AUT is implemented in the extended suite via [`src/extended_models.py`](src/extended_models.py)). Primary tables from [`src/benchmark.py`](src/benchmark.py) reproduced both in an earlier fresh clone (`4,374 s`) and on the refactored tree (`4,608.2 s`) within `0.005` pt (`54/56` rows of [`metrics_summary.csv`](results/tables/metrics_summary.csv) identical; standalone control/ablation scripts were run in the main environment).

# famdrift

Reproducible empirical evaluation of the `RFECV` + `ExtraTrees(18)` Android malware family classification pipeline under chronological splits, duplicate-vector leakage, and family-proportion shifts — **strictly a pipeline-level study on pre-extracted KronoDroid static features, not a test of MAPFam's API-package hypothesis** (KronoDroid provides no API-package columns or raw APKs).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](requirements-lock.txt) [![Tag v1.1.3](https://img.shields.io/badge/Tag-v1.1.3-0072B2.svg)](docs/FINAL_NUMBERS.md) [![Repo famdrift](https://img.shields.io/badge/GitHub-nothingbutsilly%2Ffamdrift-181717.svg)](https://github.com/nothingbutsilly/famdrift)

---

## TL;DR

On KronoDroid's real-device static features (`38,434` filtered samples across `67` families), `ET(18)` drops from `84.83%` under a random 70/30 split to `28.07%` pooled over `2017–2020`, with `22.20` pts (`39.1%`) of that drop coming from reduced seen-vector duplicate shortcut lift and `34.55` pts (`60.9%`) from lower unseen-vector accuracy (`56.98%` → `22.42%`). Matching test families across deduplicated splits leaves a `28.35`-pt net drop (`54.76%` → `26.41%`, `12.95 - 2.29 + 17.69 = 28.35`), where matching family proportions drops accuracy by `12.95` pts, date-cluster grouping *raises* accuracy by `2.29` pts (so date clustering does not explain the drop), and **`17.69` pts remain as a time-ordered split effect** (not pure drift, since cross-family feature collisions and possible batch effects, e.g. the `'6/15/2018'` cluster, unverified, remain). Without `RFECV` on all `172` features, the 10-seed SD of `ET(18)` pooled accuracy is `14.34` pts (`34.64%`), driven by `SMSreg` predictions, versus `0.99` pts SD for `ET(500)` (`30.11%`).

---

## Key Findings

All values below come directly from [FINAL_NUMBERS.md](docs/FINAL_NUMBERS.md) (10 seeds `42–51`, canonical `HighestModDate`-clustered 95% CIs; `†` marks Macro-F1 values in the bottom quarter of an upward-biased percentile bootstrap CI).

| Finding | Number | Figure |
|---|---|---|
| Random vs. dedup-matched vs. time-ordered `ET(18)` accuracy | `84.83% [83.36, 86.23]` -> `54.76% [53.06, 56.49]` -> `26.41% [22.01, 30.43]` (`POOLED 28.07%`) | [Fig. 1](docs/figures/fig1_et18_regimes.png) |
| Four-step matched-35 dedup ladder | `54.76%` -> `41.81%` (`-12.95` fams) -> `44.10%` (`+2.29` dates) -> `26.41%` (`-17.69` time-ordered split effect) | [Fig. 2](docs/figures/fig2_dedup_ladder.png) |
| `ET(18)` vs. `ET(500)` tree-sampling noise (all 172 features) | `ET18_all172` `34.64 ± 14.34%` (do not cite alone) vs. `ET500_all172` `30.11 ± 0.99% [24.21, 36.24]` | [Fig. 3](docs/figures/fig3_et18_vs_et500_variance.png) |
| `'6/15/2018'` batch effect on pooled Macro-F1 (`ET18`) | Scenario A `21.56%` (`38` fams) -> B `19.87%` (`32` fams) -> C `15.09%`† (`32` fams, excl. `6/15/18`) | [Fig. 4](docs/figures/fig4_june15_scenarios.png) |
| `SMSreg` share drives pooled accuracy & instability | `SMSreg` = `51.41%` of pooled test (`70.82%` in `2017`); excl. `SMSreg` `ET18` = `41.37% [36.35, 45.57]` | [Fig. 5](docs/figures/fig5_top3_family_share.png) |
| Date-grouped full-row control excluding `SMSreg` (`ET18`) | `79.52% [76.96, 81.76]` (`shuffled`) -> `74.86% [71.58, 77.66]` (`date_grouped`) -> `41.37%` (`temporal`) | [FINAL_NUMBERS.md](docs/FINAL_NUMBERS.md) |

---

## Figures

![Horizontal bar chart comparing ET18 accuracy across random, deduplicated, SMSreg-excluded, and time-ordered KronoDroid splits with 95% date-clustered confidence intervals](docs/figures/fig1_et18_regimes.png)

![Bar chart showing the four-step decomposition of the 28.35-point matched-35 deduplicated gap from 54.76% random to 41.81% row-shuffled, 44.10% date-grouped shuffled, and 26.41% time-ordered](docs/figures/fig2_dedup_ladder.png)

![Two-panel comparison of ET18 vs ET500 mean accuracy and +/- 1 SD on all 172 features for pooled 2017-2020 and SMSreg-excluded subsets alongside 95% date-clustered confidence intervals](docs/figures/fig3_et18_vs_et500_variance.png)

![Grouped bar chart comparing ET18 accuracy and Macro-F1 across 6/15/2018 batch-removal scenarios A, B, and C, showing a 4.78-point Macro-F1 drop when removing 6/15/2018 rows from the 32 shared families](docs/figures/fig4_june15_scenarios.png)

![Stacked bar chart showing top-3 malware family composition per window from Train <=2016 and Random 30% through 2017, 2018, 2019-2020, and Pooled 2017-2020, highlighting SMSreg dominance post-2016](docs/figures/fig5_top3_family_share.png)

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Raw KronoDroid real_malware_v1.csv<br/>(41,382 rows)"] --> B["Clean & Family Filter<br/>(drop null family/manifest, ≤1980 or after 2020, 2/29/2008;<br/>keep ≥20 samples in ≤2016 → 38,434 rows, 67 fams)"]
    B --> C["172 Static Features<br/>(6 manifest counts + 166 permissions;<br/>no API packages or syscalls)"]
    C --> D["Splits & Controls (10 seeds 42..51)<br/>Random 70/30, Temporal ≤2016 → 2017-2020,<br/>Dedup Matched-35, Row & Date-Grouped Shuffles"]
    D --> E["Train-Only RFECV + 5 Models<br/>(ET18, ET18_bal, RF100, LightGBM, XGBoost;<br/>plus ET500 all-172 reference)"]
    E --> F["Canonical Metrics & 95% Date CIs<br/>(Accuracy, Kappa, Macro-F1 present, a_u / s lift;<br/>HighestModDate bootstrap B=1000)"]
```

---

## Quickstart

Clone [`nothingbutsilly/famdrift`](https://github.com/nothingbutsilly/famdrift) and upstream [aleguma/kronodroid](https://github.com/aleguma/kronodroid) into `data/kronodroid` (no raw data or APKs are redistributed; see [data/README.md](data/README.md)). Running [`run_all.py`](scripts/run_all.py) alone takes **`~80 min` (`4,822.4s`)**; running every script in order totals **`~3 h 40 min` (`13,195s`)** across logged runs (see [docs/REPRODUCING.md](docs/REPRODUCING.md)).

### Windows (PowerShell)
```powershell
git clone https://github.com/nothingbutsilly/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid

# Run in order (pre-modeling audits < 15s total, then benchmarks/controls):
.venv\Scripts\python.exe scripts\inspect_kronodroid.py          # < 5s
.venv\Scripts\python.exe scripts\diagnose_kronodroid.py         # < 5s
.venv\Scripts\python.exe scripts\audit_real_device.py           # < 5s
.venv\Scripts\python.exe scripts\step0_step1_prepare.py         # < 5s
.venv\Scripts\python.exe scripts\run_all.py                     # ~80 min (4,822.4s)
.venv\Scripts\python.exe scripts\run_family_matched_control.py  # ~41 min (2,450.0s)
.venv\Scripts\python.exe scripts\run_229_sensitivity.py         # ~39 min (2,348.5s)
.venv\Scripts\python.exe scripts\run_sanity_checks.py           # ~3 min  (202.5s)
.venv\Scripts\python.exe scripts\run_round2_diagnostics.py      # ~7 min  (419.1s)
.venv\Scripts\python.exe scripts\run_round3_experiments.py      # ~49 min (2,952.7s)
.venv\Scripts\python.exe scripts\make_readme_figures.py         # < 5s (CSV-only)
# Total logged runtime (all scripts above): ~3 h 40 min (219m55s)
```

### Linux / macOS (`bash`)
```bash
git clone https://github.com/nothingbutsilly/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid

for s in inspect_kronodroid.py diagnose_kronodroid.py audit_real_device.py \
         step0_step1_prepare.py run_all.py run_family_matched_control.py \
         run_229_sensitivity.py run_sanity_checks.py run_round2_diagnostics.py \
         run_round3_experiments.py make_readme_figures.py; do
  .venv/bin/python "scripts/$s"
done
# Total logged runtime: ~3 h 40 min (run_all ~80m + control ~41m + 2/29 ~39m + sanity ~3m + diag ~7m + round3 ~49m)
```

---

## Repository Layout

- [docs/](docs/FINAL_NUMBERS.md) — [FINAL_NUMBERS.md](docs/FINAL_NUMBERS.md) (canonical citation table), [METHODS.md](docs/METHODS.md), [LIMITATIONS.md](docs/LIMITATIONS.md), [GLOSSARY.md](docs/GLOSSARY.md), [REPRODUCING.md](docs/REPRODUCING.md), and compact [figures/](docs/figures/fig1_et18_regimes.png).
- [results/](results/INDEX.md) — Canonical CSVs, diagnostic audits under [audits/](results/audits/kronodroid_columns_raw.txt), full-resolution 300-DPI figures, and superseded 5-seed logs quarantined in [legacy/](results/legacy/LEGACY.md) (complete inventory in [results/INDEX.md](results/INDEX.md)).
- [scripts/](scripts/run_all.py) — End-to-end 10-seed benchmark ([run_all.py](scripts/run_all.py)), shared cascade ([step0_step1_prepare.py](scripts/step0_step1_prepare.py)), controls/sensitivity ([run_family_matched_control.py](scripts/run_family_matched_control.py), [run_229_sensitivity.py](scripts/run_229_sensitivity.py), [run_round2_diagnostics.py](scripts/run_round2_diagnostics.py), [run_round3_experiments.py](scripts/run_round3_experiments.py), [run_sanity_checks.py](scripts/run_sanity_checks.py)), and README figure script ([make_readme_figures.py](scripts/make_readme_figures.py)).
- [data/](data/README.md) — Setup guide ([data/README.md](data/README.md)); upstream clones remain gitignored.
- Metadata — [CITATION.cff](CITATION.cff), [LICENSE](LICENSE), [requirements.txt](requirements.txt), and [requirements-lock.txt](requirements-lock.txt).

---

## Limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for the full, verbatim list of technical caveats:

1. **Pipeline-only scope & unequal tuning:** Evaluates `RFECV` + `ExtraTrees(18)` on `172` static features without API packages; `LightGBM` was tuned on train-only CV after default collapse while tree baselines use defaults ([METHODS.md](docs/METHODS.md)).
2. **Time-ordered split effect, not pure drift:** The `17.69`-pt deduplicated gap after family-matched and date-grouped shuffling bundles evolving families, cross-family vector collisions (`0%` `Robtes` recall), and sampling differences ([GLOSSARY.md](docs/GLOSSARY.md)).
3. **`ET(18)` CI understatement & canonical three-CIs rule:** `ET18` date CIs exclude tree-sampling seed noise (`ET18_all172` `SD = 14.34%`); always pair `ET(18)` with `ET500_all172` (`SD = 0.99%`) and quote only [metrics_summary.csv](results/metrics_summary.csv) CIs where `BOOT_SEED` offsets differ slightly ([FINAL_NUMBERS.md](docs/FINAL_NUMBERS.md)).
4. **`†` Upward Macro-F1 CI bias & date artifacts:** Rare `0%`-F1 class dropouts inflate percentile bootstrap Macro-F1 CIs (`†` rows), `'2/29/2008'` was empirically excluded (sensitivity `32.28%` vs. `28.07%`), and `'6/15/2018'` lifts pooled Macro-F1 from `15.09%`† to `21.56%` ([LIMITATIONS.md](docs/LIMITATIONS.md)).
5. **Literature verification status:** KronoDroid timestamp and family-labeling definitions in [kronodroid_literature_check.txt](results/kronodroid_literature_check.txt) are quoted from a thesis extract; journal PDF verification pending.

---

## Citation

Machine-readable citation metadata are provided in [CITATION.cff](CITATION.cff) (`famdrift`, version `1.1.3`).

---

## License

Released under the MIT License; see [LICENSE](LICENSE) (`Copyright (c) 2026 nothingbutsilly`).

---

## Acknowledgements

This benchmark builds on the **KronoDroid** dataset (Guerra-Manzanares et al., *Computers & Security* 110, 2021; [`aleguma/kronodroid`](https://github.com/aleguma/kronodroid)), evaluates the static pipeline structure from **MAPFam** (Kumar et al., IEEE SIN 2021), and is motivated by **TESSERACT**'s argument for time-aware evaluation (Pendlebury et al., USENIX Security 2019); its constraints and AUT metric are not implemented here.

*Provenance note: Analysis scripts and documentation were developed with AI coding assistants; every primary figure and summary row from [`run_all.py`](scripts/run_all.py) reproduced from a fresh clone within `0.005` pt (`54/56` rows of [`metrics_summary.csv`](results/metrics_summary.csv) identical; other scripts were not rerun in a fresh clone).*

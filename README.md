# FAMDrift — Family-Level Android Malware Drift

Reproducible benchmark measuring how exact-duplicate samples, shifting family priors, anomalous build dates, and tree-sampling variance drive accuracy collapse (`84.8%` → `28.1%`) in a static Android malware family classifier (`RFECV` + `ExtraTrees(18)`) across chronological KronoDroid splits (`2008–2020`).

This is a **pipeline-level study** on KronoDroid's `172` pre-extracted static features (`6` manifest totals + `166` binary permissions). Because KronoDroid provides neither API-package features nor raw APKs, these results do not test MAPFam's API-package hypothesis.

## Headline Results

Across `38,434` filtered KronoDroid real-device samples (`67` families; `29,513` train `<=2016`, `8,921` test `2017–2020`), exact `(vec, y)` compression collapses train rows `2.82×` (`29,513 → 10,481`) and unique test vectors `6.06×` (`8,921 → 1,472`). Full metrics and date-clustered 95% CIs are in [docs/results.md](docs/results.md) (`†` marks Macro-F1 estimates sitting in the bottom quarter of an upward-biased percentile bootstrap CI).

| Track | Model / Finding | Key Result | Runtime | Details |
|---|---|---|---|---|
| **Baseline (10-seed)** | `RFECV` `ET18` across splits | `84.83%` random → `54.76%` dedup-matched → `26.41%` dedup-temporal (`28.07 ± 3.76%` pooled; `41.37%` excl. `SMSreg`) | `4,608.2 s` (`~77 min`) | [results.md](docs/results.md) |
| **Baseline (10-seed)** | Matched-35 dedup gap ladder | `54.76%` → `41.81%` (`-12.95` proportions) → `44.10%` (`+2.29` dates) → `26.41%` (`-17.69` time split) | `2,952.7 s` (`~49 min`) | [results.md](docs/results.md) |
| **Baseline (10-seed)** | `ET18_all172` vs. `ET500_all172` | `34.64 ± 14.34%` (unstable; cite with `ET500`) vs. **`30.11 ± 0.99% [24.21, 36.24]`** | — | [limitations.md](docs/limitations.md) |
| **Fast Track (10-seed)** | `ET200_u_p05_sel_mdi` / `ET200_u_tfidf` | **`29.95%`** pooled (`+1.88` vs `ET18`, `3.94 s/seed`); `ET200_u_tfidf` **`46.32%`** excl. `SMSreg` (`+4.95`) | `1,416.6 s` (`23.6 min` total¹) | [results.md](docs/results.md#fast-track-results-10-seed-benchmarkpy---mode-fast) |
| **Fast Track (10-seed)** | `FastDriftBlend` | **`26.17%`** MF1 (`+2.53` vs `RF100`), **`30.10%`** dedup-temporal, **`89.39%`** `non_generic_63` (`57.99%` excl. `SMSreg`) | `28.54 s/seed` (`6.37×` vs base) | [results.md](docs/results.md#fast-track-results-10-seed-benchmarkpy---mode-fast) |
| **Extended (Seed 42)** | `ET500_invdup_veclbl_p05` | **`32.51%`** pooled (`45.12%` excl. `SMSreg`), `82.23%` Top-3 / `86.03%` Top-5, `36.11%` equal-span AUT | `4,195.7 s` (`~70 min`) | [results.md](docs/results.md#extended-track-results-seed-42-extended_modelspy) |
| **Extended (Seed 42)** | Calibration & rejection (`ET500_all172`) | `OOF_Sigmoid_CV3` ECE `0.193 → 0.148`; `TS16` AURC `0.550 → 0.518` (`54.55%` acc at `40%` cov.) | — | [results.md](docs/results.md#extended-track-results-seed-42-extended_modelspy) |

¹ *Measured 10-seed `benchmark.py --mode fast` across all 5 regimes incl. `XGB_u_exact_b64` (`temporal_le2016`: `31.15 s/seed` = **`5.83×`**, or `12.67 s/seed` = **`14.35×`** excl. `XGB`, vs. baseline `181.75 s/seed`).*

## Visual Overview

All `12` figures live in [`results/figures/`](results/figures/) at full native resolution (displayed compactly below in landscape, square, and portrait layouts).

<p align="center">
  <img src="results/figures/fast_speed_vs_accuracy.png" alt="Fast Track vs. Baseline Speed-Accuracy Pareto Frontier" width="760">
  <br><sub><b>Fast Track vs. Baseline Pareto frontier</b> — log-scale wall-clock time per seed vs. pooled/excl. <code>SMSreg</code> accuracy and Macro-F1 (10 seeds).</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/accuracy_across_splits.png" alt="ET18 accuracy across random, deduplicated, and time-ordered splits" width="355">
      <br><sub><b>Accuracy across splits</b> — random, dedup, and time-ordered <code>ET(18)</code>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/dedup_gap_decomposition.png" alt="Four-step matched-35 dedup gap decomposition" width="375">
      <br><sub><b>Matched-35 dedup ladder</b> — <code>28.35</code>-pt gap decomposition.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/et18_vs_et500_variance.png" alt="ET18 vs ET500 variance comparison across 10 seeds" width="315">
      <br><sub><b>Tree-sampling noise</b> — <code>ET(18)</code> vs. <code>ET(500)</code> (all 172 features).</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/top3_family_shares.png" alt="Top-3 family share shift across windows" width="365">
      <br><sub><b>Family share shift</b> — <code>SMSreg</code> is <code>51.4%</code> of pooled test.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/june15_2018_scenarios.png" alt="6/15/2018 batch effect on pooled Accuracy and Macro-F1" width="355">
      <br><sub><b>6/15/2018 batch effect</b> — pooled Acc &amp; Macro-F1 scenarios.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/extended_model_comparison.png" alt="Extended benchmark temporal model and ablation comparison" width="335">
      <br><sub><b>Extended benchmark (Seed 42)</b> — pooled Acc, excl. <code>SMSreg</code> &amp; MF1.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="results/figures/extended_calibration_rejection_aut.png" alt="Extended probability calibration, risk-coverage abstention, and AUT" width="760">
  <br><sub><b>Extended diagnostics (Seed 42)</b> — probability calibration (ECE), risk-coverage abstention (AURC), and window-weighted AUT.</sub>
</p>

## Quickstart

Clone this repo and [aleguma/kronodroid](https://github.com/aleguma/kronodroid) into `data/kronodroid` (no APKs or datasets are redistributed; see [data/README.md](data/README.md)). Full script order, flags, and runtimes are in [docs/reproducing.md](docs/reproducing.md).

**Windows (PowerShell):**
```powershell
git clone https://github.com/shrihxn/famdrift.git
cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt -r requirements-dev.txt

# Fast synthetic unit tests (34 tests, no KronoDroid download needed)
.venv\Scripts\python.exe -m pytest tests\ -v

# Download KronoDroid and run the fast 10-seed track (~23.6 min incl. XGB; add --no-gbdt for faster run)
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv\Scripts\python.exe src\benchmark.py --mode fast
.venv\Scripts\python.exe src\make_figures.py --mode fast

# Optional: reproduce baseline tables (~77 min) or extended Seed-42 suite (~70 min)
.venv\Scripts\python.exe src\benchmark.py --mode baseline --no-timing-diff
.venv\Scripts\python.exe src\benchmark.py --mode extended --seeds 42
.venv\Scripts\python.exe src\make_figures.py --mode all
```

**Linux / macOS (`bash`):**
```bash
git clone https://github.com/shrihxn/famdrift.git && cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt -r requirements-dev.txt
.venv/bin/python -m pytest tests/ -v

git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
.venv/bin/python src/benchmark.py --mode fast
.venv/bin/python src/make_figures.py --mode fast
```

## Repository Structure

| Path | Contents |
|---|---|
| `src/` | [`data_prep.py`](src/data_prep.py), [`audit_dataset.py`](src/audit_dataset.py), [`eval_utils.py`](src/eval_utils.py), [`benchmark.py`](src/benchmark.py) (CLI), [`fast_models.py`](src/fast_models.py), [`extended_models.py`](src/extended_models.py), [`family_matched_controls.py`](src/family_matched_controls.py), [`ablations_and_date_controls.py`](src/ablations_and_date_controls.py), [`feb29_sensitivity.py`](src/feb29_sensitivity.py), [`cv_and_batch_diagnostics.py`](src/cv_and_batch_diagnostics.py), [`label_consistency_probe.py`](src/label_consistency_probe.py), [`make_figures.py`](src/make_figures.py) |
| `tests/` | `34` synthetic-data `pytest` unit, fast-model, and schema-regression tests ([`synthetic_fixtures.py`](tests/synthetic_fixtures.py)) |
| [`docs/`](docs/results.md) | Markdown docs only: [`results.md`](docs/results.md), [`methodology.md`](docs/methodology.md), [`limitations.md`](docs/limitations.md), [`reproducing.md`](docs/reproducing.md), [`glossary.md`](docs/glossary.md) |
| [`results/`](results/README.md) | Canonical & extended CSVs in `tables/`, text audits in `diagnostics/`, all `12` PNG plots in `figures/`, gitignored RFECV/selector/tuning caches in `cache/` |
| [`data/`](data/README.md) | KronoDroid download instructions (gitignored) |

## Key Caveats

Full details and supporting numbers are in [docs/limitations.md](docs/limitations.md):

1. **Scope & unequal tuning:** Only `172` static manifest/permission features are used; baseline `LightGBM` was CV-tuned after default collapse (`29.35%` train acc) while tree baselines use defaults.
2. **Time-ordered split effect vs. pure drift:** The `17.69`-pt dedup temporal drop bundles temporal evolution with cross-family vector collisions (`0%` recall on `Robtes`) and sampling shifts.
3. **Tree-sampling noise & CI precedence:** Canonical `RFECV` `ET18` (`28.07 ± 3.76%`) differs from no-`RFECV` `ET18_all172` (`34.64 ± 14.34%`); `ET18` date CIs exclude between-seed variance. Always cite `ET500_all172` (`30.11 ± 0.99%`) alongside `ET18` and prefer [`metrics_summary.csv`](results/tables/metrics_summary.csv) CIs.
4. **Macro-F1 CI bias & date clusters:** Sparse bootstrap draws drop rare `0%`-F1 families (`†` rows). Keeping `'2/29/2008'` shifts pooled `ET18` (`32.28%` vs. `28.07%`), and `'6/15/2018'` lifts pooled Macro-F1 from `15.09%`† to `21.56%`.
5. **Extended / fast nuances:** `extended_models.py` results are single-seed (`42`); `LightGBM` collapses under `inv_dup` weights (`2.02%` / `13.17%`); `TF-IDF` boosts `excl_SMSreg` (`46.32%`) while slightly trailing pooled (`27.62%`); `non_generic_63` still retains `SMSreg` (`4,586 / 5,843` rows).

## Citation, License & Releases

- **License:** MIT ([LICENSE](LICENSE), `Copyright (c) 2026 shrihxn`).
- **Citation:** See [CITATION.cff](CITATION.cff). Built on **KronoDroid** (Guerra-Manzanares et al., *Computers & Security* 110, 2021; definitions in [kronodroid_definitions.txt](results/diagnostics/kronodroid_definitions.txt) pending journal PDF verification), evaluating **MAPFam**'s static pipeline (Kumar et al., IEEE SIN 2021), and motivated by **TESSERACT** (Pendlebury et al., USENIX Security 2019).
- **Release policy:** Only the latest GitHub release is kept on the Releases page; all historical git tags remain in git history ([docs/reproducing.md](docs/reproducing.md#5-release--tag-policy)).

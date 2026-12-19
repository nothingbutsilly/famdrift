"""End-to-end reproducibility runner for the KronoDroid static malware family benchmark.

Executes:
1. Dataset date-cluster inspection and sequential filtering cascade (via data_prep).
2. 5-model comparison (ET18, ET18_bal, RF100, LightGBM, XGBoost) across 3 regimes (10 seeds [42..51]):
   - Random 70/30
   - Dedup Random 70/30
   - Temporal <=2016 -> 2017, 2018, 2019-2020, 2018_excl_6_15_2018, POOLED_2017_2020,
     POOLED_2017_2020_excl_6_15_2018, POOLED_2017_2020_excl_SMSreg
   - Dedup Temporal <=2016 for ET18 decomposition completeness
3. Metrics per (model, regime, window): accuracy, kappa, weighted-F1, macro-F1 over present
   families, test-majority oracle accuracy, train-majority baseline accuracy,
   10-seed SD, and HighestModDate-clustered bootstrap 95% CIs (B=1000) across all regimes.
4. Accuracy decomposition table (s, a_s, a_u, a_u term, s*(a_s - a_u) lift, random-vs-temporal gap).
5. Per-family recall & precision (>=30 test rows in 2017+) with unique-vector counts,
   per-window unique-vector counts, top-3 family shares, and dedup counts.
6. Summary PNG figures (300 DPI), RFECV Seed 42 curves, runtime log, and results/README.md.

Usage:
    python src/benchmark.py [--mode {baseline,extended,fast,all}] [--cache-rfecv | --no-cache-rfecv] [--deterministic-rfecv] [--no-timing-diff] [--selector {mdi_et100,rfecv_u,none}] [--no-gbdt] [--dataset {kronodroid,synthetic}]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

try:
    from data_prep import (
        GENERIC_FAMILIES,
        apply_cutoff_filter,
        dedup_rows_with_inverse,
        filter_dataset,
        format_env_summary,
        get_feature_columns,
        inspect_date_clusters,
        load_clean_base,
        load_real_malware,
        make_dedup_dataset,
        row_bytes_keys,
    )
    from eval_utils import (
        BOOT_SEED,
        N_BOOT,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        cm_metrics,
        point_metrics,
        seen_unseen_decomposition,
    )
except ImportError:  # pragma: no cover
    from src.data_prep import (
        GENERIC_FAMILIES,
        apply_cutoff_filter,
        dedup_rows_with_inverse,
        filter_dataset,
        format_env_summary,
        get_feature_columns,
        inspect_date_clusters,
        load_clean_base,
        load_real_malware,
        make_dedup_dataset,
        row_bytes_keys,
    )
    from src.eval_utils import (
        BOOT_SEED,
        N_BOOT,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        cm_metrics,
        point_metrics,
        seen_unseen_decomposition,
    )

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
DIAG_DIR = RESULTS_DIR / "diagnostics"
FIGURES_DIR = RESULTS_DIR / "figures"
SEEDS = list(range(42, 52))
CUTOFF_YEAR = 2016


def make_models(seed: int) -> list[tuple[str, object]]:
    return [
        ("ET18", ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)),
        ("ET18_bal", ExtraTreesClassifier(n_estimators=18, class_weight="balanced", random_state=seed, n_jobs=-1)),
        ("RF100", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)),
        (
            "LightGBM",
            lgb.LGBMClassifier(
                n_estimators=250,
                learning_rate=0.02,
                num_leaves=31,
                min_child_samples=20,
                colsample_bytree=0.8,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
        ("XGBoost", xgb.XGBClassifier(n_estimators=100, random_state=seed, n_jobs=-1, tree_method="hist", eval_metric="mlogloss")),
    ]


class CachedRFECVResult:
    """Lightweight RFECV-compatible object restored from disk cache."""

    def __init__(
        self,
        support_: np.ndarray,
        n_features_: int,
        cv_results_: dict[str, np.ndarray],
    ) -> None:
        self.support_ = np.asarray(support_, dtype=bool)
        self.n_features_ = int(n_features_)
        self.cv_results_ = cv_results_

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X)[:, self.support_]


def _build_rfecv_estimator(
    seed: int,
    estimator_cfg: dict[str, Any] | None,
    deterministic: bool,
) -> RandomForestClassifier | ExtraTreesClassifier:
    cfg = dict(estimator_cfg) if estimator_cfg is not None else {}
    est_kind = str(cfg.pop("type", cfg.pop("estimator", cfg.pop("name", "rf")))).lower()
    cfg.setdefault("n_estimators", 50)
    cfg.setdefault("random_state", int(seed))
    if deterministic:
        cfg["n_jobs"] = 1
    else:
        cfg.setdefault("n_jobs", -1)

    if est_kind in ("rf", "randomforest", "randomforestclassifier"):
        return RandomForestClassifier(**cfg)
    if est_kind in ("et", "extratrees", "extratreesclassifier"):
        return ExtraTreesClassifier(**cfg)
    raise ValueError(f"Unsupported RFECV estimator type {est_kind!r}; expected 'rf' or 'et'.")


def _prepare_rfecv_cv(cv: int | Any, seed: int) -> tuple[Any, dict[str, Any]]:
    if isinstance(cv, (int, np.integer)):
        n_splits = int(cv)
        return (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed)),
            {"kind": "StratifiedKFold", "n_splits": n_splits, "shuffle": True},
        )
    if hasattr(cv, "split"):
        params = cv.get_params() if hasattr(cv, "get_params") else repr(cv)
        return cv, {"kind": type(cv).__name__, "params": params}

    splits = [(np.ascontiguousarray(tr), np.ascontiguousarray(va)) for tr, va in cv]
    split_hashes = [
        [
            list(tr.shape),
            str(tr.dtype),
            hashlib.sha256(tr).hexdigest(),
            list(va.shape),
            str(va.dtype),
            hashlib.sha256(va).hexdigest(),
        ]
        for tr, va in splits
    ]
    return splits, {"kind": "explicit_splits", "splits": split_hashes}


def fit_rfecv_only(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    step: int = 5,
    cv: int | Any = 3,
    estimator_cfg: dict[str, Any] | None = None,
    scoring: str = "accuracy",
    use_cache: bool | None = None,
    deterministic: bool | None = None,
) -> RFECV | CachedRFECVResult:
    """Fit RFECV (with optional disk caching under results/cache and deterministic n_jobs=1)."""
    cache_enabled = (
        os.environ.get("FAMDRIFT_CACHE_RFECV", "1") != "0"
        if use_cache is None
        else bool(use_cache)
    )
    det_flag = (
        os.environ.get("FAMDRIFT_DETERMINISTIC_RFECV", "0") == "1"
        if deterministic is None
        else bool(deterministic)
    )

    X_arr = np.ascontiguousarray(X_tr)
    y_arr = np.ascontiguousarray(y_tr)
    cv_obj, cv_sig = _prepare_rfecv_cv(cv, seed)

    cache_dir = RESULTS_DIR / "cache"
    key_payload = {
        "x_sha256": hashlib.sha256(X_arr).hexdigest(),
        "x_shape": list(X_arr.shape),
        "x_dtype": str(X_arr.dtype),
        "y_sha256": hashlib.sha256(y_arr).hexdigest(),
        "y_shape": list(y_arr.shape),
        "y_dtype": str(y_arr.dtype),
        "step": step,
        "cv": cv_sig,
        "scoring": scoring,
        "estimator_cfg": estimator_cfg,
        "seed": int(seed),
        "deterministic": det_flag,
    }
    cache_key = hashlib.sha256(
        json.dumps(key_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:32]
    cache_path = cache_dir / f"rfecv_{cache_key}.npz"

    if cache_enabled and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            return CachedRFECVResult(
                support_=np.array(cached["support_"], dtype=bool),
                n_features_=int(cached["n_features_"]),
                cv_results_={
                    "n_features": np.array(cached["cv_n_features"], dtype=int),
                    "mean_test_score": np.array(cached["cv_mean_test_score"], dtype=np.float64),
                    "std_test_score": np.array(cached["cv_std_test_score"], dtype=np.float64),
                },
            )

    est = _build_rfecv_estimator(seed=seed, estimator_cfg=estimator_cfg, deterministic=det_flag)
    rfecv = RFECV(estimator=est, step=step, cv=cv_obj, scoring=scoring, n_jobs=1)
    rfecv.fit(X_arr, y_arr)

    if cache_enabled:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_dir / f"rfecv_{cache_key}.{os.getpid()}.tmp.npz"
        np.savez_compressed(
            tmp_path,
            support_=np.asarray(rfecv.support_, dtype=bool),
            n_features_=np.asarray(int(rfecv.n_features_), dtype=np.int64),
            cv_n_features=np.asarray(rfecv.cv_results_["n_features"], dtype=np.int64),
            cv_mean_test_score=np.asarray(rfecv.cv_results_["mean_test_score"], dtype=np.float64),
            cv_std_test_score=np.asarray(rfecv.cv_results_["std_test_score"], dtype=np.float64),
        )
        os.replace(tmp_path, cache_path)

    return rfecv


def _round_or_nan(val: float, digits: int = 4) -> float:
    fval = float(val)
    return float("nan") if np.isnan(fval) else round(fval, digits)


def _make_metrics_record(
    regime: str,
    window: str,
    model: str,
    n_rows: int,
    n_present_fams: int,
    n_unique_dates: int,
    agg: dict[str, float],
    test_maj_acc: float,
    test_maj_ci: tuple[float, float] | np.ndarray,
    train_maj_acc: float,
    train_maj_ci: tuple[float, float] | np.ndarray,
) -> dict[str, Any]:
    return {
        "regime": regime,
        "window": window,
        "model": model,
        "n_rows": int(n_rows),
        "n_present_fams": int(n_present_fams),
        "n_unique_dates": int(n_unique_dates),
        **agg,
        "test_maj_acc": _round_or_nan(test_maj_acc),
        "test_maj_date_ci_lo": _round_or_nan(test_maj_ci[0]),
        "test_maj_date_ci_hi": _round_or_nan(test_maj_ci[1]),
        "train_maj_acc": _round_or_nan(train_maj_acc),
        "train_maj_date_ci_lo": _round_or_nan(train_maj_ci[0]),
        "train_maj_date_ci_hi": _round_or_nan(train_maj_ci[1]),
    }


def _make_decomp_record(
    regime: str,
    window: str,
    decomp_list: list[dict[str, float]],
    n_test_override: int | None = None,
) -> dict[str, Any]:
    return {
        "regime": regime,
        "window": window,
        "n_test": int(n_test_override) if n_test_override is not None else int(decomp_list[0]["n_test"]),
        "s_pct": round(float(np.mean([d["s_pct"] for d in decomp_list])), 4),
        "a_s_pct": round(float(np.mean([d["a_s_pct"] for d in decomp_list])), 4),
        "a_u_pct": round(float(np.mean([d["a_u_pct"] for d in decomp_list])), 4),
        "acc_pct": round(float(np.mean([d["acc_pct"] for d in decomp_list])), 4),
        "term_au_pct": round(float(np.mean([d["term_au_pct"] for d in decomp_list])), 4),
        "term_seen_lift_pct": round(float(np.mean([d["term_seen_lift_pct"] for d in decomp_list])), 4),
    }


def extract_curve_df(rfecv: RFECV | CachedRFECVResult, label: str) -> pd.DataFrame:
    return pd.DataFrame({
        "regime": label,
        "n_features": np.asarray(rfecv.cv_results_["n_features"], dtype=int),
        "selected_n_features": int(rfecv.n_features_),
        "mean_cv_acc": np.asarray(rfecv.cv_results_["mean_test_score"], dtype=float),
        "std_cv_acc": np.asarray(rfecv.cv_results_["std_test_score"], dtype=float),
    })


def run_baseline(
    use_cache: bool | None = None,
    deterministic: bool | None = None,
    no_timing_diff: bool = False,
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    def _log_step(msg: str, elapsed: float | None = None) -> None:
        if no_timing_diff or elapsed is None:
            log_lines.append(msg)
        else:
            log_lines.append(f"{msg}: {elapsed:.2f}s")

    log_lines: list[str] = [
        "=== BENCHMARK REPRODUCIBILITY & TIMING LOG ===",
        f"Environment: numpy={np.__version__}, pandas={pd.__version__}, scikit-learn={sklearn.__version__}, "
        f"lightgbm={lgb.__version__}, xgboost={xgb.__version__}",
        f"Seeds: {SEEDS} (n=10), Bootstrap B={N_BOOT} (seed={BOOT_SEED}), Cutoff={CUTOFF_YEAR}",
        "Deviations logged: RFECV uses step=5, cv=3, RandomForest(n_estimators=50); "
        "dedup collapses identical (172-vec, MalFamily) keeping earliest HighestModDate and drops FakeNotify (<3 rows) -> 66 families; "
        "RF100 and XGBoost run at default n_estimators=100 (tree_method='hist' for XGBoost). "
        "LightGBM default (lr=0.1, num_leaves=31, min_child_samples=20) collapsed on 67 imbalanced classes "
        "(seed-42 Random 70/30 train acc=29.35%, test acc=29.25%, emitting repeated "
        "'[LightGBM] [Warning] No further splits with positive gain, best gain: -inf' and "
        "'[LightGBM] [Warning] Stopped training because there are no more leaves that meet the split requirements'). "
        "Train-only 3-fold CV on <=2016 training set (172 features) compared: "
        "lr=0.01/ne=100 (80.10%), lr=0.01/ne=300 (82.44%), lr=0.02/ne=200/mc=10 (82.67%), "
        "lr=0.02/ne=200/nl=63 (83.05%), and lr=0.02/ne=250/nl=31/mc=20/colsample_bytree=0.8 (83.06%). "
        "Selected lr=0.02, n_estimators=250, num_leaves=31, min_child_samples=20, colsample_bytree=0.8.",
        "",
    ]

    # 1. Dataset filtering cascade and date-cluster manifest
    t0 = time.perf_counter()
    df_raw = load_real_malware()
    feature_cols = get_feature_columns(df_raw)
    cluster_txt = inspect_date_clusters(df_raw, feature_cols)
    _, cascade_txt, kept_families_chk, _ = filter_dataset(df_raw)
    if not (DIAG_DIR / "filtering_manifest.txt").exists():
        env_txt = format_env_summary(len(feature_cols))
        (DIAG_DIR / "filtering_manifest.txt").write_text(
            "\n\n".join([env_txt, cluster_txt, cascade_txt]) + "\n", encoding="utf-8"
        )
    del df_raw
    _log_step("[1] Dataset filter manifest", time.perf_counter() - t0)

    df_base, feature_cols = load_clean_base()
    df_shared, kept_fams = apply_cutoff_filter(df_base, CUTOFF_YEAR)
    assert kept_fams == kept_families_chk
    n_classes = len(kept_fams)
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}

    # Dedup table (before dropping FakeNotify) + Dedup modeling set (66 fams)
    df_sorted = df_shared.sort_values("_h_date", kind="mergesort")
    df_dedup_raw = df_sorted.drop_duplicates(subset=feature_cols + ["MalFamily"], keep="first").copy()
    vc_tr_b = df_shared[df_shared["_h_year"] <= CUTOFF_YEAR]["MalFamily"].value_counts()
    vc_te_b = df_shared[df_shared["_h_year"] > CUTOFF_YEAR]["MalFamily"].value_counts()
    vc_all_b = df_shared["MalFamily"].value_counts()
    vc_tr_a = df_dedup_raw[df_dedup_raw["_h_year"] <= CUTOFF_YEAR]["MalFamily"].value_counts()
    vc_te_a = df_dedup_raw[df_dedup_raw["_h_year"] > CUTOFF_YEAR]["MalFamily"].value_counts()
    vc_all_a = df_dedup_raw["MalFamily"].value_counts()

    dedup_rows = []
    for fam in sorted(kept_fams, key=lambda f: -int(vc_all_b.get(f, 0))):
        pb_tot = int(vc_all_b.get(fam, 0))
        pa_tot = int(vc_all_a.get(fam, 0))
        dedup_rows.append({
            "family": fam,
            "is_generic": fam in GENERIC_FAMILIES,
            "pre_train_le2016": int(vc_tr_b.get(fam, 0)),
            "pre_test_gt2016": int(vc_te_b.get(fam, 0)),
            "pre_total": pb_tot,
            "dedup_train_le2016": int(vc_tr_a.get(fam, 0)),
            "dedup_test_gt2016": int(vc_te_a.get(fam, 0)),
            "dedup_total": pa_tot,
            "retention_pct": round(100.0 * pa_tot / pb_tot, 2) if pb_tot else 0.0,
        })
    pd.DataFrame(dedup_rows).to_csv(TABLES_DIR / "dedup_family_counts.csv", index=False)

    df_dedup, kept_fams_dedup, _ = make_dedup_dataset(df_shared, feature_cols, CUTOFF_YEAR)
    n_classes_dedup = len(kept_fams_dedup)
    fam_to_idx_dedup = {f: i for i, f in enumerate(kept_fams_dedup)}

    # --- Top-3 Family Share & Per-Window Unique-Vector Summary CSV ---
    sss42 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr42, te42 = next(sss42.split(df_shared[feature_cols], df_shared["MalFamily"]))
    sss42_d = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr42_d, te42_d = next(sss42_d.split(df_dedup[feature_cols], df_dedup["MalFamily"]))
    te_df_base = df_shared[df_shared["_h_year"] > CUTOFF_YEAR]
    tr_df_base = df_shared[df_shared["_h_year"] <= CUTOFF_YEAR]

    def vec_label_pairs(df_sub: pd.DataFrame) -> tuple[list[bytes], set[bytes], set[tuple[bytes, str]]]:
        ks = row_bytes_keys(df_sub[feature_cols].to_numpy(dtype=np.float32))
        pairs = set(zip(ks, df_sub["MalFamily"].tolist()))
        return ks, set(ks), pairs

    _, _, tr_t_pairs = vec_label_pairs(tr_df_base)
    _, _, tr_r42_pairs = vec_label_pairs(df_shared.iloc[tr42])
    _, _, tr_dr42_pairs = vec_label_pairs(df_dedup.iloc[tr42_d])

    top3_windows = [
        ("train_le2016", tr_df_base, tr_t_pairs),
        ("random_30pct_seed42", df_shared.iloc[te42], tr_r42_pairs),
        ("dedup_random_30pct_seed42", df_dedup.iloc[te42_d], tr_dr42_pairs),
        ("temporal_2017", te_df_base[te_df_base["_h_window"] == "2017"], tr_t_pairs),
        ("temporal_2018", te_df_base[te_df_base["_h_window"] == "2018"], tr_t_pairs),
        ("temporal_2018_excl_6_15_2018", te_df_base[(te_df_base["_h_window"] == "2018") & (te_df_base["_h_str"] != "6/15/2018")], tr_t_pairs),
        ("temporal_2019_2020", te_df_base[te_df_base["_h_window"] == "2019-2020"], tr_t_pairs),
        ("temporal_POOLED_2017_2020", te_df_base, tr_t_pairs),
        ("temporal_POOLED_excl_6_15_2018", te_df_base[te_df_base["_h_str"] != "6/15/2018"], tr_t_pairs),
        ("temporal_POOLED_excl_SMSreg", te_df_base[te_df_base["MalFamily"] != "SMSreg"], tr_t_pairs),
    ]
    top3_records = []
    for wname, wdf, ref_tr_pairs in top3_windows:
        vc = wdf["MalFamily"].value_counts()
        n_w = len(wdf)
        _, u_vecs, u_pairs = vec_label_pairs(wdf)
        novel_pairs = 0 if wname == "train_le2016" else len(u_pairs - ref_tr_pairs)
        rec = {
            "window": wname,
            "n_rows": n_w,
            "n_families": int(wdf["MalFamily"].nunique()),
            "n_unique_172_vecs": len(u_vecs),
            "n_unique_vec_label_pairs": len(u_pairs),
            "n_novel_vec_label_vs_train": novel_pairs,
        }
        for rank in range(3):
            if rank < len(vc):
                rec[f"top{rank+1}_family"] = vc.index[rank]
                rec[f"top{rank+1}_count"] = int(vc.iloc[rank])
                rec[f"top{rank+1}_share_pct"] = round(100.0 * int(vc.iloc[rank]) / n_w, 2)
            else:
                rec[f"top{rank+1}_family"] = ""
                rec[f"top{rank+1}_count"] = 0
                rec[f"top{rank+1}_share_pct"] = 0.0
        top3_records.append(rec)
    pd.DataFrame(top3_records).to_csv(TABLES_DIR / "top_family_shares.csv", index=False)

    metrics_records: list[dict] = []
    decomp_records: list[dict] = []
    curve_dfs: list[pd.DataFrame] = []

    model_names = [m[0] for m in make_models(SEEDS[0])]

    # 2. Temporal <= 2016
    t_step = time.perf_counter()
    df_t = df_shared.copy()
    df_t["_y"] = [fam_to_idx[f] for f in df_t["MalFamily"]]
    tr_df = df_t[df_t["_h_year"] <= CUTOFF_YEAR]
    te_df = df_t[df_t["_h_year"] > CUTOFF_YEAR]
    X_tr_t = tr_df[feature_cols].to_numpy(dtype=np.float32)
    y_tr_t = tr_df["_y"].to_numpy(dtype=np.int32)
    train_maj_cls_t = int(np.bincount(y_tr_t, minlength=n_classes).argmax())

    temp_windows = [
        ("2017", te_df[te_df["_h_window"] == "2017"]),
        ("2018", te_df[te_df["_h_window"] == "2018"]),
        ("2019-2020", te_df[te_df["_h_window"] == "2019-2020"]),
        ("2018_excl_6_15_2018", te_df[(te_df["_h_window"] == "2018") & (te_df["_h_str"] != "6/15/2018")]),
        ("POOLED_2017_2020", te_df),
        ("POOLED_2017_2020_excl_6_15_2018", te_df[te_df["_h_str"] != "6/15/2018"]),
        ("POOLED_2017_2020_excl_SMSreg", te_df[te_df["MalFamily"] != "SMSreg"]),
    ]

    win_preds_t = {wn: {m: [] for m in model_names} for wn, _ in temp_windows}
    win_ytrue_t = {wn: wdf["_y"].to_numpy(dtype=np.int32) for wn, wdf in temp_windows}
    win_dates_t = {wn: wdf["_h_str"].to_numpy() for wn, wdf in temp_windows}
    win_X_t = {wn: wdf[feature_cols].to_numpy(dtype=np.float32) for wn, wdf in temp_windows}
    win_present_t = {wn: np.unique(win_ytrue_t[wn]).astype(np.int32) for wn, _ in temp_windows}

    temp_train_accs = {m: [] for m in model_names}
    temp_recalls = {m: np.zeros((len(SEEDS), n_classes), dtype=float) for m in model_names}
    temp_precs = {m: np.zeros((len(SEEDS), n_classes), dtype=float) for m in model_names}
    et18_decomp_temp: dict[str, list[dict[str, float]]] = {wn: [] for wn, _ in temp_windows}

    for s_i, seed in enumerate(SEEDS):
        rfecv = fit_rfecv_only(X_tr_t, y_tr_t, seed, use_cache=use_cache, deterministic=deterministic)
        sel = rfecv.support_
        if seed == 42:
            curve_dfs.append(extract_curve_df(rfecv, "PRIMARY_TEMPORAL_cutoff_2016"))
        X_tr_sel = X_tr_t[:, sel]
        fitted = []
        for mname, clf in make_models(seed):
            clf.fit(X_tr_sel, y_tr_t)
            temp_train_accs[mname].append(100.0 * float((clf.predict(X_tr_sel) == y_tr_t).mean()))
            fitted.append((mname, clf))
        for wn, _ in temp_windows:
            Xw = win_X_t[wn]
            Xw_sel = Xw[:, sel]
            Xw_u_sel, inv = dedup_rows_with_inverse(Xw_sel)
            yw = win_ytrue_t[wn]
            for mname, clf in fitted:
                yp = clf.predict(Xw_u_sel)[inv].astype(np.int32)
                win_preds_t[wn][mname].append(yp)
                if mname == "ET18":
                    et18_decomp_temp[wn].append(seen_unseen_decomposition(X_tr_t, Xw, yw, yp))
                if wn == "POOLED_2017_2020":
                    cm_s = np.bincount(yw * n_classes + yp, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
                    tp = np.diag(cm_s).astype(float)
                    sup_r = cm_s.sum(axis=1).astype(float)
                    sup_p = cm_s.sum(axis=0).astype(float)
                    temp_recalls[mname][s_i] = np.divide(tp, sup_r, out=np.zeros_like(tp), where=sup_r > 0) * 100.0
                    temp_precs[mname][s_i] = np.divide(tp, sup_p, out=np.zeros_like(tp), where=sup_p > 0) * 100.0

    for wn, _ in temp_windows:
        yw = win_ytrue_t[wn]
        pres = win_present_t[wn]
        n_w = len(yw)
        date_bw, n_dates_w = build_date_cluster_boot_weights(win_dates_t[wn], BOOT_SEED + 777 + sum(ord(c) for c in wn))

        # Majority baselines (test-majority oracle & train-majority baseline) hoisted with all (model, seed) draws
        maj_pt = 100.0 * float(np.bincount(yw, minlength=n_classes).max() / n_w)
        tr_maj_pt = 100.0 * float((yw == train_maj_cls_t).mean())
        preds_for_win = {
            f"{mname}__s{s_i}": win_preds_t[wn][mname][s_i]
            for mname in model_names
            for s_i in range(len(SEEDS))
        }
        dbo, maj_date_b, tr_maj_date_b = bootstrap_from_weights(
            yw, preds_for_win, n_classes, pres, date_bw, train_maj_cls=train_maj_cls_t
        )
        maj_d_lo, maj_d_hi = np.percentile(maj_date_b, [2.5, 97.5])
        tr_maj_d_lo, tr_maj_d_hi = np.percentile(tr_maj_date_b, [2.5, 97.5])

        for mname in model_names:
            pts = [point_metrics(yw, yp, n_classes, pres) for yp in win_preds_t[wn][mname]]
            boot_list = [dbo[f"{mname}__s{s_i}"] for s_i in range(len(SEEDS))]
            metrics_records.append(
                _make_metrics_record(
                    regime="temporal_le2016",
                    window=wn,
                    model=mname,
                    n_rows=n_w,
                    n_present_fams=int(len(pres)),
                    n_unique_dates=n_dates_w,
                    agg=aggregate_seed_and_boot_metrics(pts, boot_list, round_digits=4),
                    test_maj_acc=maj_pt,
                    test_maj_ci=(maj_d_lo, maj_d_hi),
                    train_maj_acc=tr_maj_pt,
                    train_maj_ci=(tr_maj_d_lo, tr_maj_d_hi),
                )
            )

        # ET18 decomposition row
        decomp_records.append(_make_decomp_record("temporal_le2016", wn, et18_decomp_temp[wn]))

    _log_step("[2] Temporal <=2016 (10 seeds x 5 models + date-cluster bootstrap)", time.perf_counter() - t_step)
    log_lines.append("  Train accuracies (%, mean +/- std): " + " | ".join(
        f"{m}={np.mean(temp_train_accs[m]):.2f}+/-{np.std(temp_train_accs[m], ddof=1):.2f}" for m in model_names
    ))

    # 3. Random 70/30 full
    t_step = time.perf_counter()
    X_all = df_shared[feature_cols].to_numpy(dtype=np.float32)
    y_all = np.array([fam_to_idx[f] for f in df_shared["MalFamily"]], dtype=np.int32)
    all_labels = np.arange(n_classes, dtype=np.int32)
    matched38_labels = win_present_t["POOLED_2017_2020"]
    rand_date_mult, rand_date_inv, _ = build_shared_date_cluster_mult(df_shared["_h_str"].to_numpy(), BOOT_SEED + 333)
    rand_n_dates: list[int] = []

    rand_pts = {m: [] for m in model_names}
    rand_matched_pts = {m: [] for m in model_names}
    rand_train_accs = {m: [] for m in model_names}
    rand_maj_pts: list[float] = []
    rand_train_maj_pts: list[float] = []
    rand_date_boot_all = {m: [] for m in model_names}
    rand_date_boot_m38 = {m: [] for m in model_names}
    rand_maj_date_boot: list[np.ndarray] = []
    rand_train_maj_date_boot: list[np.ndarray] = []
    rand_recalls = {m: np.zeros((len(SEEDS), n_classes), dtype=float) for m in model_names}
    rand_precs = {m: np.zeros((len(SEEDS), n_classes), dtype=float) for m in model_names}
    et18_decomp_rand: list[dict[str, float]] = []

    for s_i, seed in enumerate(SEEDS):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, te_idx = next(sss.split(X_all, y_all))
        X_tr, X_te = X_all[tr_idx], X_all[te_idx]
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]
        train_maj_cls_r = int(np.bincount(y_tr, minlength=n_classes).argmax())
        rand_n_dates.append(int(df_shared["_h_str"].iloc[te_idx].nunique()))

        rfecv = fit_rfecv_only(X_tr, y_tr, seed, use_cache=use_cache, deterministic=deterministic)
        sel = rfecv.support_
        if seed == 42:
            curve_dfs.append(extract_curve_df(rfecv, "PRIMARY_RANDOM_cutoff_2016"))
        X_tr_sel, X_te_sel = X_tr[:, sel], X_te[:, sel]

        preds = {}
        for mname, clf in make_models(seed):
            clf.fit(X_tr_sel, y_tr)
            rand_train_accs[mname].append(100.0 * float((clf.predict(X_tr_sel) == y_tr).mean()))
            yp = clf.predict(X_te_sel).astype(np.int32)
            preds[mname] = yp
            rand_pts[mname].append(point_metrics(y_te, yp, n_classes, all_labels))
            _, _, _, mf1_m38, _ = point_metrics(y_te, yp, n_classes, matched38_labels)
            rand_matched_pts[mname].append(mf1_m38)
            if mname == "ET18":
                rand_maj_pts.append(rand_pts[mname][-1][4])
                rand_train_maj_pts.append(100.0 * float((y_te == train_maj_cls_r).mean()))
                et18_decomp_rand.append(seen_unseen_decomposition(X_tr, X_te, y_te, yp))

            cm_s = np.bincount(y_te * n_classes + yp, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
            tp = np.diag(cm_s).astype(float)
            sup_r = cm_s.sum(axis=1).astype(float)
            sup_p = cm_s.sum(axis=0).astype(float)
            rand_recalls[mname][s_i] = np.divide(tp, sup_r, out=np.zeros_like(tp), where=sup_r > 0) * 100.0
            rand_precs[mname][s_i] = np.divide(tp, sup_p, out=np.zeros_like(tp), where=sup_p > 0) * 100.0

        dbw = rand_date_mult[:, rand_date_inv[te_idx]]
        dbo, dmb, tr_dmb = bootstrap_from_weights(y_te, preds, n_classes, all_labels, dbw, train_maj_cls_r)
        dbm38, _, _ = bootstrap_from_weights(y_te, preds, n_classes, matched38_labels, dbw, train_maj_cls_r)
        rand_maj_date_boot.append(dmb)
        rand_train_maj_date_boot.append(tr_dmb)
        for mname in model_names:
            rand_date_boot_all[mname].append(dbo[mname])
            rand_date_boot_m38[mname].append(dbm38[mname])

    maj_rd_lo, maj_rd_hi = np.percentile(np.mean(rand_maj_date_boot, axis=0), [2.5, 97.5])
    tr_maj_rd_lo, tr_maj_rd_hi = np.percentile(np.mean(rand_train_maj_date_boot, axis=0), [2.5, 97.5])
    rand_dates_avg = int(round(float(np.mean(rand_n_dates))))
    rand_maj_mean = float(np.mean(rand_maj_pts))
    rand_train_maj_mean = float(np.mean(rand_train_maj_pts))
    for mname in model_names:
        metrics_records.append(
            _make_metrics_record(
                regime="random_70_30",
                window="all_67_families",
                model=mname,
                n_rows=len(y_te),
                n_present_fams=n_classes,
                n_unique_dates=rand_dates_avg,
                agg=aggregate_seed_and_boot_metrics(rand_pts[mname], rand_date_boot_all[mname], round_digits=4),
                test_maj_acc=rand_maj_mean,
                test_maj_ci=(maj_rd_lo, maj_rd_hi),
                train_maj_acc=rand_train_maj_mean,
                train_maj_ci=(tr_maj_rd_lo, tr_maj_rd_hi),
            )
        )
        # Also record matched-38 macro-F1 row (NaN-padded for accuracy/kappa/wf1/majority cols)
        agg_m38 = aggregate_seed_and_boot_metrics(
            [(np.nan, np.nan, np.nan, v) for v in rand_matched_pts[mname]],
            rand_date_boot_m38[mname],
            round_digits=4,
        )
        for prefix in ("acc", "kappa", "wf1"):
            for suffix in ("mean", "std", "date_ci_lo", "date_ci_hi"):
                agg_m38[f"{prefix}_{suffix}"] = np.nan
        metrics_records.append(
            _make_metrics_record(
                regime="random_70_30",
                window="matched_2017_2020_38_fams",
                model=mname,
                n_rows=len(y_te),
                n_present_fams=int(len(matched38_labels)),
                n_unique_dates=rand_dates_avg,
                agg=agg_m38,
                test_maj_acc=np.nan,
                test_maj_ci=(np.nan, np.nan),
                train_maj_acc=np.nan,
                train_maj_ci=(np.nan, np.nan),
            )
        )

    decomp_records.append(_make_decomp_record("random_70_30", "all_67_families", et18_decomp_rand))
    _log_step("[3] Random 70/30 (10 seeds x 5 models + date-cluster bootstrap)", time.perf_counter() - t_step)
    log_lines.append("  Train accuracies (%, mean +/- std): " + " | ".join(
        f"{m}={np.mean(rand_train_accs[m]):.2f}+/-{np.std(rand_train_accs[m], ddof=1):.2f}" for m in model_names
    ))

    # 4. Dedup Random 70/30 (+ Matched-35 Dedup Random + Dedup Temporal ET18)
    t_step = time.perf_counter()
    X_d = df_dedup[feature_cols].to_numpy(dtype=np.float32)
    y_d = np.array([fam_to_idx_dedup[f] for f in df_dedup["MalFamily"]], dtype=np.int32)
    all_labels_d = np.arange(n_classes_dedup, dtype=np.int32)
    tr_dd = df_dedup[df_dedup["_h_year"] <= CUTOFF_YEAR]
    te_dd = df_dedup[df_dedup["_h_year"] > CUTOFF_YEAR]
    dedup_temp_35_labels = np.array(
        sorted({fam_to_idx_dedup[f] for f in te_dd["MalFamily"]}), dtype=np.int32
    )
    dedup_date_mult, dedup_date_inv, _ = build_shared_date_cluster_mult(df_dedup["_h_str"].to_numpy(), BOOT_SEED + 444)
    dr_n_dates: list[int] = []
    dr35_n_dates: list[int] = []
    dr35_n_rows: list[int] = []

    dr_pts = {m: [] for m in model_names}
    dr35_pts = {m: [] for m in model_names}
    dr_train_accs = {m: [] for m in model_names}
    dr_maj_pts: list[float] = []
    dr_train_maj_pts: list[float] = []
    dr35_maj_pts: list[float] = []
    dr35_train_maj_pts: list[float] = []
    dr_date_boot = {m: [] for m in model_names}
    dr35_date_boot = {m: [] for m in model_names}
    dr_maj_date_boot: list[np.ndarray] = []
    dr_train_maj_date_boot: list[np.ndarray] = []
    dr35_maj_date_boot: list[np.ndarray] = []
    dr35_train_maj_date_boot: list[np.ndarray] = []
    et18_decomp_dedup_rand: list[dict[str, float]] = []
    et18_decomp_dedup_rand35: list[dict[str, float]] = []

    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, te_idx = next(sss.split(X_d, y_d))
        X_tr, X_te = X_d[tr_idx], X_d[te_idx]
        y_tr, y_te = y_d[tr_idx], y_d[te_idx]
        train_maj_cls_d = int(np.bincount(y_tr, minlength=n_classes_dedup).argmax())
        dr_n_dates.append(int(df_dedup["_h_str"].iloc[te_idx].nunique()))
        mask35 = np.isin(y_te, dedup_temp_35_labels)
        y_te35 = y_te[mask35]
        te_idx35 = te_idx[mask35]
        dr35_n_rows.append(int(mask35.sum()))
        dr35_n_dates.append(int(df_dedup["_h_str"].iloc[te_idx35].nunique()))

        rfecv = fit_rfecv_only(X_tr, y_tr, seed, use_cache=use_cache, deterministic=deterministic)
        sel = rfecv.support_
        X_tr_sel, X_te_sel = X_tr[:, sel], X_te[:, sel]

        preds = {}
        preds35 = {}
        for mname, clf in make_models(seed):
            clf.fit(X_tr_sel, y_tr)
            dr_train_accs[mname].append(100.0 * float((clf.predict(X_tr_sel) == y_tr).mean()))
            yp = clf.predict(X_te_sel).astype(np.int32)
            preds[mname] = yp
            preds35[mname] = yp[mask35]
            dr_pts[mname].append(point_metrics(y_te, yp, n_classes_dedup, all_labels_d))
            dr35_pts[mname].append(point_metrics(y_te35, yp[mask35], n_classes_dedup, dedup_temp_35_labels))
            if mname == "ET18":
                dr_maj_pts.append(dr_pts[mname][-1][4])
                dr_train_maj_pts.append(100.0 * float((y_te == train_maj_cls_d).mean()))
                dr35_maj_pts.append(dr35_pts[mname][-1][4])
                dr35_train_maj_pts.append(100.0 * float((y_te35 == train_maj_cls_d).mean()))
                et18_decomp_dedup_rand.append(seen_unseen_decomposition(X_tr, X_te, y_te, yp))
                et18_decomp_dedup_rand35.append(seen_unseen_decomposition(X_tr, X_te[mask35], y_te35, yp[mask35]))

        dbw = dedup_date_mult[:, dedup_date_inv[te_idx]]
        dbo, dmb, tr_dmb = bootstrap_from_weights(y_te, preds, n_classes_dedup, all_labels_d, dbw, train_maj_cls_d)
        dr_maj_date_boot.append(dmb)
        dr_train_maj_date_boot.append(tr_dmb)

        dbw35 = dedup_date_mult[:, dedup_date_inv[te_idx35]]
        dbo35, dmb35, tr_dmb35 = bootstrap_from_weights(y_te35, preds35, n_classes_dedup, dedup_temp_35_labels, dbw35, train_maj_cls_d)
        dr35_maj_date_boot.append(dmb35)
        dr35_train_maj_date_boot.append(tr_dmb35)

        for mname in model_names:
            dr_date_boot[mname].append(dbo[mname])
            dr35_date_boot[mname].append(dbo35[mname])

    maj_drd_lo, maj_drd_hi = np.percentile(np.mean(dr_maj_date_boot, axis=0), [2.5, 97.5])
    tr_maj_drd_lo, tr_maj_drd_hi = np.percentile(np.mean(dr_train_maj_date_boot, axis=0), [2.5, 97.5])
    dr_dates_avg = int(round(float(np.mean(dr_n_dates))))

    maj_dr35d_lo, maj_dr35d_hi = np.percentile(np.mean(dr35_maj_date_boot, axis=0), [2.5, 97.5])
    tr_maj_dr35d_lo, tr_maj_dr35d_hi = np.percentile(np.mean(dr35_train_maj_date_boot, axis=0), [2.5, 97.5])
    dr35_rows_avg = int(round(float(np.mean(dr35_n_rows))))
    dr35_dates_avg = int(round(float(np.mean(dr35_n_dates))))

    dr_maj_mean = float(np.mean(dr_maj_pts))
    dr_train_maj_mean = float(np.mean(dr_train_maj_pts))
    dr35_maj_mean = float(np.mean(dr35_maj_pts))
    dr35_train_maj_mean = float(np.mean(dr35_train_maj_pts))
    for mname in model_names:
        for wlbl, pts_src, db_src, nr_val, nf_val, nd_val, tmj_val, tmj_d, trj_val, trj_d in [
            ("all_66_families", dr_pts[mname], dr_date_boot[mname], len(y_te), n_classes_dedup, dr_dates_avg,
             dr_maj_mean, (maj_drd_lo, maj_drd_hi), dr_train_maj_mean, (tr_maj_drd_lo, tr_maj_drd_hi)),
            ("matched_dedup_35_fams", dr35_pts[mname], dr35_date_boot[mname], dr35_rows_avg, int(len(dedup_temp_35_labels)), dr35_dates_avg,
             dr35_maj_mean, (maj_dr35d_lo, maj_dr35d_hi), dr35_train_maj_mean, (tr_maj_dr35d_lo, tr_maj_dr35d_hi)),
        ]:
            metrics_records.append(
                _make_metrics_record(
                    regime="dedup_random_70_30",
                    window=wlbl,
                    model=mname,
                    n_rows=nr_val,
                    n_present_fams=nf_val,
                    n_unique_dates=nd_val,
                    agg=aggregate_seed_and_boot_metrics(pts_src, db_src, round_digits=4),
                    test_maj_acc=tmj_val,
                    test_maj_ci=tmj_d,
                    train_maj_acc=trj_val,
                    train_maj_ci=trj_d,
                )
            )

    decomp_records.append(_make_decomp_record("dedup_random_70_30", "all_66_families", et18_decomp_dedup_rand))
    decomp_records.append(
        _make_decomp_record(
            "dedup_random_70_30",
            "matched_dedup_35_fams",
            et18_decomp_dedup_rand35,
            n_test_override=int(round(float(np.mean(dr35_n_rows)))),
        )
    )

    # Also run Dedup Temporal ET18 (10 seeds) with full metrics + date-clustered CIs
    X_tr_dd = tr_dd[feature_cols].to_numpy(dtype=np.float32)
    y_tr_dd = np.array([fam_to_idx_dedup[f] for f in tr_dd["MalFamily"]], dtype=np.int32)
    X_te_dd = te_dd[feature_cols].to_numpy(dtype=np.float32)
    y_te_dd = np.array([fam_to_idx_dedup[f] for f in te_dd["MalFamily"]], dtype=np.int32)
    train_maj_cls_dd_t = int(np.bincount(y_tr_dd, minlength=n_classes_dedup).argmax())
    dd_preds_t: list[np.ndarray] = []
    et18_decomp_dedup_temp: list[dict[str, float]] = []
    for seed in SEEDS:
        rfecv = fit_rfecv_only(X_tr_dd, y_tr_dd, seed, use_cache=use_cache, deterministic=deterministic)
        sel = rfecv.support_
        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)
        et.fit(X_tr_dd[:, sel], y_tr_dd)
        yp = et.predict(X_te_dd[:, sel]).astype(np.int32)
        dd_preds_t.append(yp)
        et18_decomp_dedup_temp.append(seen_unseen_decomposition(X_tr_dd, X_te_dd, y_te_dd, yp))

    dd_date_bw, dd_n_dates = build_date_cluster_boot_weights(te_dd["_h_str"].to_numpy(), BOOT_SEED + 666)
    dd_pts = [point_metrics(y_te_dd, yp, n_classes_dedup, dedup_temp_35_labels) for yp in dd_preds_t]
    dd_preds_dict = {f"ET18__s{s_i}": dd_preds_t[s_i] for s_i in range(len(SEEDS))}
    dd_dbo, dd_maj_db, dd_tr_maj_db = bootstrap_from_weights(
        y_te_dd, dd_preds_dict, n_classes_dedup, dedup_temp_35_labels, dd_date_bw, train_maj_cls_dd_t
    )
    dd_maj_d_lo, dd_maj_d_hi = np.percentile(dd_maj_db, [2.5, 97.5])
    dd_tr_maj_d_lo, dd_tr_maj_d_hi = np.percentile(dd_tr_maj_db, [2.5, 97.5])
    metrics_records.append(
        _make_metrics_record(
            regime="dedup_temporal_le2016",
            window="POOLED_2017_2020",
            model="ET18",
            n_rows=len(y_te_dd),
            n_present_fams=int(len(dedup_temp_35_labels)),
            n_unique_dates=dd_n_dates,
            agg=aggregate_seed_and_boot_metrics(
                dd_pts, [dd_dbo[f"ET18__s{s_i}"] for s_i in range(len(SEEDS))], round_digits=4
            ),
            test_maj_acc=float(dd_pts[0][4]),
            test_maj_ci=(dd_maj_d_lo, dd_maj_d_hi),
            train_maj_acc=100.0 * float((y_te_dd == train_maj_cls_dd_t).mean()),
            train_maj_ci=(dd_tr_maj_d_lo, dd_tr_maj_d_hi),
        )
    )
    decomp_records.append(_make_decomp_record("dedup_temporal_le2016", "POOLED_2017_2020", et18_decomp_dedup_temp))
    _log_step("[4] Dedup Random (all 66 + matched 35) + Dedup Temporal ET18", time.perf_counter() - t_step)
    log_lines.append("  Train accuracies (%, mean +/- std): " + " | ".join(
        f"{m}={np.mean(dr_train_accs[m]):.2f}+/-{np.std(dr_train_accs[m], ddof=1):.2f}" for m in model_names
    ))

    # 5. Export tables and logs
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(TABLES_DIR / "metrics_summary.csv", index=False)

    decomp_df = pd.DataFrame(decomp_records)
    rand_row = decomp_df[decomp_df["regime"] == "random_70_30"].iloc[0]
    decomp_df["gap_vs_random_acc_pct"] = (rand_row["acc_pct"] - decomp_df["acc_pct"]).round(4)
    decomp_df["gap_from_au_pct"] = (rand_row["term_au_pct"] - decomp_df["term_au_pct"]).round(4)
    decomp_df["gap_from_seen_lift_pct"] = (rand_row["term_seen_lift_pct"] - decomp_df["term_seen_lift_pct"]).round(4)
    decomp_df.to_csv(TABLES_DIR / "accuracy_decomposition.csv", index=False)

    # Per-family recall & precision (>=30 test rows in 2017+) with unique-vector counts
    tr_keys_t = row_bytes_keys(X_tr_t)
    te_keys_t = row_bytes_keys(win_X_t["POOLED_2017_2020"])
    rand_te42_df = df_shared.iloc[te42]
    rand_te42_keys = row_bytes_keys(rand_te42_df[feature_cols].to_numpy(dtype=np.float32))
    tr_fams_list = tr_df["MalFamily"].tolist()
    te_fams_list = te_df["MalFamily"].tolist()
    r42_fams_list = rand_te42_df["MalFamily"].tolist()

    key_to_tr_fams: dict[bytes, set[str]] = {}
    fam_tr_uvecs: dict[str, set[bytes]] = {}
    for k, f in zip(tr_keys_t, tr_fams_list):
        key_to_tr_fams.setdefault(k, set()).add(f)
        fam_tr_uvecs.setdefault(f, set()).add(k)
    fam_te_uvecs: dict[str, set[bytes]] = {}
    for k, f in zip(te_keys_t, te_fams_list):
        fam_te_uvecs.setdefault(f, set()).add(k)
    fam_r42_uvecs: dict[str, set[bytes]] = {}
    for k, f in zip(rand_te42_keys, r42_fams_list):
        fam_r42_uvecs.setdefault(f, set()).add(k)

    sss42_counts = rand_te42_df["MalFamily"].value_counts()
    fams_ge30 = sorted([f for f, c in vc_te_b.items() if int(c) >= 30], key=lambda f: -int(vc_te_b[f]))
    pf_records = []
    for fam in fams_ge30:
        fi = fam_to_idx[fam]
        tr_uv = fam_tr_uvecs.get(fam, set())
        te_uv = fam_te_uvecs.get(fam, set())
        novel_uv = te_uv - tr_uv
        other_tr_uv = {k for k in te_uv if any(of != fam for of in key_to_tr_fams.get(k, set()))}
        rec = {
            "family": fam,
            "is_generic": fam in GENERIC_FAMILIES,
            "train_le2016_n": int(vc_tr_b.get(fam, 0)),
            "train_le2016_unique_vecs": len(tr_uv),
            "test_2017plus_n": int(vc_te_b.get(fam, 0)),
            "test_2017plus_unique_vecs": len(te_uv),
            "test_2017plus_novel_vecs_not_in_same_fam_train": len(novel_uv),
            "test_2017plus_vecs_in_other_train_fams": len(other_tr_uv),
            "random_test_n_seed42": int(sss42_counts.get(fam, 0)),
            "random_test_unique_vecs_seed42": len(fam_r42_uvecs.get(fam, set())),
        }
        for mname in model_names:
            rec[f"temp_recall_mean_{mname}"] = round(float(temp_recalls[mname][:, fi].mean()), 2)
            rec[f"temp_recall_std_{mname}"] = round(float(temp_recalls[mname][:, fi].std(ddof=1)), 2)
            rec[f"temp_prec_mean_{mname}"] = round(float(temp_precs[mname][:, fi].mean()), 2)
            rec[f"temp_prec_std_{mname}"] = round(float(temp_precs[mname][:, fi].std(ddof=1)), 2)
            rec[f"rand_recall_mean_{mname}"] = round(float(rand_recalls[mname][:, fi].mean()), 2)
            rec[f"rand_recall_std_{mname}"] = round(float(rand_recalls[mname][:, fi].std(ddof=1)), 2)
            rec[f"rand_prec_mean_{mname}"] = round(float(rand_precs[mname][:, fi].mean()), 2)
            rec[f"rand_prec_std_{mname}"] = round(float(rand_precs[mname][:, fi].std(ddof=1)), 2)
        pf_records.append(rec)
    pd.DataFrame(pf_records).to_csv(TABLES_DIR / "per_family_recall.csv", index=False)

    # RFECV Seed 42 CSV + TXT
    curves_all = pd.concat(curve_dfs, ignore_index=True)
    curves_all.to_csv(TABLES_DIR / "rfecv_curve_seed42.csv", index=False)
    txt_curve_lines: list[str] = []
    for reg_name, grp in curves_all.groupby("regime", sort=False):
        txt_curve_lines.append(f"=== RFECV CV-SCORE CURVE (Seed 42: {reg_name}) ===")
        txt_curve_lines.append(f"Selected n_features = {int(grp['selected_n_features'].iloc[0])}")
        txt_curve_lines.append("n_features | mean_cv_acc | std_cv_acc")
        for _, r in grp.iterrows():
            txt_curve_lines.append(f"{int(r['n_features']):10d} | {r['mean_cv_acc']:11.6f} | {r['std_cv_acc']:10.6f}")
        txt_curve_lines.append("")
    (DIAG_DIR / "rfecv_curve_seed42.txt").write_text("\n".join(txt_curve_lines), encoding="utf-8")

    # 6. PNG Figures
    t_fig = time.perf_counter()
    make_figures(metrics_df, decomp_df, curves_all)
    _log_step("[5] CSV export & PNG figures", time.perf_counter() - t_fig)
    if not no_timing_diff:
        log_lines.append(f"Total elapsed: {time.perf_counter() - t_total:.2f}s")

    (DIAG_DIR / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"benchmark.py completed in {time.perf_counter() - t_total:.1f}s")


def make_figures(metrics_df: pd.DataFrame, decomp_df: pd.DataFrame, curves_df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "figure.dpi": 300})
    models_plot = ["ET18", "ET18_bal", "RF100", "XGBoost", "LightGBM"]
    colors = {"ET18": "#1f77b4", "ET18_bal": "#ff7f0e", "RF100": "#2ca02c", "XGBoost": "#9467bd", "LightGBM": "#d62728"}
    win_order = [
        ("random_70_30", "all_67_families", "Random\n70/30"),
        ("dedup_random_70_30", "all_66_families", "Dedup\nRandom"),
        ("temporal_le2016", "2017", "2017"),
        ("temporal_le2016", "2018", "2018"),
        ("temporal_le2016", "2019-2020", "2019–2020"),
        ("temporal_le2016", "POOLED_2017_2020", "Pooled\n2017–20"),
        ("temporal_le2016", "POOLED_2017_2020_excl_SMSreg", "Pooled excl.\nSMSreg"),
    ]

    # Fig 1: Accuracy by window with uniform date-clustered CIs
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    x = np.arange(len(win_order))
    width = 0.15
    for idx_m, m in enumerate(models_plot):
        ys, err_lo, err_hi = [], [], []
        for reg, win, _ in win_order:
            sub = metrics_df[(metrics_df["regime"] == reg) & (metrics_df["window"] == win) & (metrics_df["model"] == m)]
            r = sub.iloc[0]
            ys.append(r["acc_mean"])
            lo = r["acc_date_ci_lo"]
            hi = r["acc_date_ci_hi"]
            err_lo.append(max(0.0, r["acc_mean"] - lo))
            err_hi.append(max(0.0, hi - r["acc_mean"]))
        offset = (idx_m - 2) * width
        ax.bar(x + offset, ys, width, label=m, color=colors[m], alpha=0.88, yerr=[err_lo, err_hi], capsize=2.5, error_kw={"lw": 1.0})

    # Plot isolated per-window test-majority oracle and train-majority baseline thresholds (unconnected across categories)
    for xi, (reg, win, _) in enumerate(win_order):
        sub = metrics_df[(metrics_df["regime"] == reg) & (metrics_df["window"] == win) & (metrics_df["model"] == "ET18")]
        r0 = sub.iloc[0]
        ax.hlines(
            r0["test_maj_acc"],
            xi - 0.37,
            xi + 0.37,
            colors="black",
            linestyles="--",
            linewidth=1.8,
            zorder=6,
            label="Test-majority oracle" if xi == 0 else None,
        )
        ax.hlines(
            r0["train_maj_acc"],
            xi - 0.37,
            xi + 0.37,
            colors="#444444",
            linestyles=":",
            linewidth=2.0,
            zorder=6,
            label="Train-majority baseline" if xi == 0 else None,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in win_order])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title(
        "Accuracy by Regime & Temporal Window (10-Seed Mean; Error Bars = Date-Clustered 95% CI, Excl. Seed SD)\n"
        "HighestModDate-Clustered Bootstrap Used Uniformly Across All Regimes (ET18_bal 2017 Seed SD = ±19.4 pts)",
        fontsize=10.3,
    )
    ax.legend(ncol=4, frameon=True, fontsize=8.2)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_by_window.png", dpi=300)
    plt.close(fig)

    # Fig 2: Macro-F1 by window (using matched 38-family random baseline for fair comparison)
    win_order_mf1 = [
        ("random_70_30", "matched_2017_2020_38_fams", "Random 70/30\n(Matched 38 Fams)"),
        ("dedup_random_70_30", "all_66_families", "Dedup Random\n(66 Fams)"),
        ("temporal_le2016", "2017", "2017\n(30 Fams)"),
        ("temporal_le2016", "2018", "2018\n(36 Fams)"),
        ("temporal_le2016", "2019-2020", "2019–2020\n(14 Fams)"),
        ("temporal_le2016", "POOLED_2017_2020", "Pooled 2017–20\n(38 Fams)"),
        ("temporal_le2016", "POOLED_2017_2020_excl_SMSreg", "Pooled excl. SMSreg\n(37 Fams)"),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    x = np.arange(len(win_order_mf1))
    for idx_m, m in enumerate(models_plot):
        ys, err_lo, err_hi = [], [], []
        for reg, win, _ in win_order_mf1:
            sub = metrics_df[(metrics_df["regime"] == reg) & (metrics_df["window"] == win) & (metrics_df["model"] == m)]
            r = sub.iloc[0]
            ys.append(r["mf1_present_mean"])
            lo = r["mf1_present_date_ci_lo"]
            hi = r["mf1_present_date_ci_hi"]
            err_lo.append(max(0.0, r["mf1_present_mean"] - lo))
            err_hi.append(max(0.0, hi - r["mf1_present_mean"]))
        offset = (idx_m - 2) * width
        ax.bar(x + offset, ys, width, label=m, color=colors[m], alpha=0.88, yerr=[err_lo, err_hi], capsize=2.5, error_kw={"lw": 1.0})

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in win_order_mf1])
    ax.set_ylabel("Macro-F1 over Present Families (%)")
    ax.set_ylim(0, 85)
    ax.set_title(
        "Macro-F1 by Regime & Window (10-Seed Mean; Error Bars = Date-Clustered 95% CI, Excl. Seed SD)\n"
        "Matched 38-Family Random vs. Temporal Present Families (Uniform HighestModDate-Clustered CIs)",
        fontsize=10.3,
    )
    ax.legend(ncol=3, frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "macro_f1_by_window.png", dpi=300)
    plt.close(fig)

    # Fig 3: ET18 Accuracy Decomposition (a_u + s*(a_s - a_u)), hatching negative loss cleanly
    dec_order = [
        ("random_70_30", "all_67_families", "Random\n70/30"),
        ("dedup_random_70_30", "all_66_families", "Dedup\nRandom"),
        ("temporal_le2016", "2017", "2017"),
        ("temporal_le2016", "2018", "2018"),
        ("temporal_le2016", "2018_excl_6_15_2018", "2018 excl.\n6/15/18"),
        ("temporal_le2016", "2019-2020", "2019–2020"),
        ("temporal_le2016", "POOLED_2017_2020", "Pooled\n2017–20"),
        ("temporal_le2016", "POOLED_2017_2020_excl_SMSreg", "Pooled excl.\nSMSreg"),
        ("dedup_random_70_30", "matched_dedup_35_fams", "Dedup Rand\n(35 Fams)"),
        ("dedup_temporal_le2016", "POOLED_2017_2020", "Dedup Temp\n(35 Fams)"),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    xd = np.arange(len(dec_order))
    au_vals, lift_vals, s_labels = [], [], []
    for reg, win, _ in dec_order:
        r = decomp_df[(decomp_df["regime"] == reg) & (decomp_df["window"] == win)].iloc[0]
        au_vals.append(r["term_au_pct"])
        lift_vals.append(r["term_seen_lift_pct"])
        s_labels.append(f"s={r['s_pct']:.1f}%")

    au_arr = np.array(au_vals)
    lift_arr = np.array(lift_vals)
    pos_lift = np.where(lift_arr >= 0, lift_arr, 0.0)
    neg_lift = np.where(lift_arr < 0, lift_arr, 0.0)

    ax.bar(xd, au_arr, 0.55, label=r"Unseen-vector baseline ($a_u$)", color="#4c72b0")
    ax.bar(xd, pos_lift, 0.55, bottom=au_arr, label=r"Seen-vector lift ($s(a_s - a_u) > 0$)", color="#dd8452")
    ax.bar(
        xd,
        neg_lift,
        0.55,
        bottom=au_arr,
        label=r"Conflicting-label loss ($s(a_s - a_u) < 0$, $a_s=0$)",
        color="#d62728",
        hatch="///",
        edgecolor="white",
    )
    for i, (tot, au_v, lf_v, sl) in enumerate(zip(au_arr + lift_arr, au_arr, lift_arr, s_labels)):
        y_top = max(tot, au_v)
        if lf_v < 0:
            ax.hlines(tot, i - 0.275, i + 0.275, colors="black", linewidth=1.8, zorder=5)
            ax.text(i, y_top + 1.8, f"Acc={tot:.1f}%\n(a_u={au_v:.1f}%, {sl})", ha="center", va="bottom", fontsize=7.6)
        else:
            ax.text(i, y_top + 1.8, f"{tot:.1f}%\n({sl})", ha="center", va="bottom", fontsize=8.0)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, _, lbl in dec_order])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(-5, 102)
    ax.set_title(r"ET(18) Accuracy Decomposition (10 Seeds): $\mathrm{Acc} = a_u + s(a_s - a_u)$")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_decomposition.png", dpi=300)
    plt.close(fig)

    # Fig 4: RFECV Seed 42 Curves
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for reg, color, lbl in [
        ("PRIMARY_RANDOM_cutoff_2016", "#1f77b4", "Random 70/30 (argmax=67)"),
        ("PRIMARY_TEMPORAL_cutoff_2016", "#d62728", "Temporal <=2016 (argmax=77)"),
    ]:
        sub = curves_df[curves_df["regime"] == reg].sort_values("n_features")
        ax.plot(sub["n_features"], sub["mean_cv_acc"] * 100.0, marker="o", markersize=3.5, color=color, label=lbl)
        ax.fill_between(
            sub["n_features"],
            (sub["mean_cv_acc"] - sub["std_cv_acc"]) * 100.0,
            (sub["mean_cv_acc"] + sub["std_cv_acc"]) * 100.0,
            color=color,
            alpha=0.15,
        )
        sel_n = int(sub["selected_n_features"].iloc[0])
        sel_acc = float(sub[sub["n_features"] == sel_n]["mean_cv_acc"].iloc[0]) * 100.0
        ax.axvline(sel_n, color=color, linestyle="--", linewidth=1.1, alpha=0.75)
        ax.scatter([sel_n], [sel_acc], color=color, s=50, zorder=5)

    rand_et18_row = metrics_df[
        (metrics_df["regime"] == "random_70_30")
        & (metrics_df["window"] == "all_67_families")
        & (metrics_df["model"] == "ET18")
    ].iloc[0]
    rand_et18_acc = float(rand_et18_row["acc_mean"])
    pooled_et18_row = metrics_df[
        (metrics_df["regime"] == "temporal_le2016")
        & (metrics_df["window"] == "POOLED_2017_2020")
        & (metrics_df["model"] == "ET18")
    ].iloc[0]
    pooled_et18_acc = float(pooled_et18_row["acc_mean"])
    ax.axhline(
        rand_et18_acc,
        color="#1f77b4",
        linestyle="-.",
        linewidth=1.6,
        label=f"Random 70/30 ET(18) test acc (10-seed mean: {rand_et18_acc:.1f}%)",
    )
    ax.axhline(
        pooled_et18_acc,
        color="#d62728",
        linestyle=":",
        linewidth=1.8,
        label=f"Pooled 2017–2020 ET(18) temporal test acc (10-seed mean: {pooled_et18_acc:.1f}%)",
    )

    ax.set_xlabel("Number of Features Selected (RFECV step=5, cv=3)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("RFECV 3-Fold CV Curves (Seed 42) vs. Test Accuracy (10-Seed Mean)")
    ax.set_ylim(20, 92)
    ax.legend(loc="center right", frameon=True, fontsize=8.3)
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rfecv_curves_seed42.png", dpi=300)
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the KronoDroid static malware family benchmark.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "extended", "fast", "all"],
        default="baseline",
        help="Benchmark suite to run (default: baseline).",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache-rfecv",
        dest="cache_rfecv",
        action="store_true",
        default=None,
        help="Enable RFECV disk caching under results/cache/ (default).",
    )
    cache_group.add_argument(
        "--no-cache-rfecv",
        dest="cache_rfecv",
        action="store_false",
        help="Disable RFECV disk caching.",
    )
    parser.add_argument(
        "--deterministic-rfecv",
        action="store_true",
        default=False,
        help="Set n_jobs=1 on RFECV estimators for bit-exact RFECV curves.",
    )
    parser.add_argument(
        "--no-timing-diff",
        action="store_true",
        default=False,
        help="Omit wall-clock durations from run_log.txt.",
    )
    parser.add_argument(
        "--selector",
        choices=["mdi_et100", "rfecv_u", "none"],
        default="mdi_et100",
        help="Feature selector for --mode fast (default: mdi_et100).",
    )
    parser.add_argument(
        "--no-gbdt",
        action="store_true",
        default=False,
        help="Exclude GBDT (XGB_u_exact_b64) in --mode fast.",
    )
    parser.add_argument(
        "--dataset",
        choices=["kronodroid", "synthetic"],
        default="kronodroid",
        help="Dataset for --mode fast (default: kronodroid).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.cache_rfecv is True:
        os.environ["FAMDRIFT_CACHE_RFECV"] = "1"
    elif args.cache_rfecv is False:
        os.environ["FAMDRIFT_CACHE_RFECV"] = "0"
    if args.deterministic_rfecv:
        os.environ["FAMDRIFT_DETERMINISTIC_RFECV"] = "1"

    resolved_cache = (
        os.environ.get("FAMDRIFT_CACHE_RFECV", "1") != "0"
        if args.cache_rfecv is None
        else bool(args.cache_rfecv)
    )
    resolved_det = True if args.deterministic_rfecv else None

    if args.mode in ("baseline", "all"):
        run_baseline(
            use_cache=resolved_cache,
            deterministic=resolved_det,
            no_timing_diff=bool(args.no_timing_diff),
        )
    if args.mode in ("extended", "all"):
        try:
            from extended_models import run_extended_benchmark
        except ImportError:  # pragma: no cover
            from src.extended_models import run_extended_benchmark
        det_bool = bool(args.deterministic_rfecv) or (
            os.environ.get("FAMDRIFT_DETERMINISTIC_RFECV", "0") == "1"
        )
        run_extended_benchmark(use_cache=resolved_cache, deterministic=det_bool)
    if args.mode in ("fast", "all"):
        try:
            from fast_models import run_fast_benchmark
        except ImportError:  # pragma: no cover
            from src.fast_models import run_fast_benchmark
        run_fast_benchmark(
            dataset=args.dataset,
            selector=args.selector,
            include_gbdt=not args.no_gbdt,
            use_cache=resolved_cache,
            include_timing=not bool(args.no_timing_diff),
        )


if __name__ == "__main__":
    main()

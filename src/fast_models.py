"""Fast drift-resilient models, exact-duplicate compression pipeline, and MDI/RFECV_u selector.

Implements:
- `select_features_fast`: disk-cached one-shot ExtraTrees MDI (`mdi_et100`), collapsed `RFECV`
  (`rfecv_u`), or pass-through (`none`) feature selection.
- `FastDrift` model suite fit on collapsed exact `(vec, y)` rows and predicting on unique
  test vectors mapped back via 1D inverse index (`dedup_rows_with_inverse`):
  `ET200_u_exact_172`, `ET200_u_p05_sel_mdi`, `ET200_u_tfidf`, `RF200_u_p05_tfidf`,
  `KNN5_cos_perms_u`, optional `XGB_u_exact_b64`, and soft-vote `FastDriftBlend`.
- `predict_with_exact_backoff`: collision-aware probability blending helper.
- `run_fast_benchmark`: evaluates all models across `temporal_le2016` (7 windows),
  `random_70_30`, `dedup_random_70_30`, `dedup_temporal_le2016`, and `non_generic_63`
  with date-clustered 95% CIs (`CANONICAL_BOOT_OFFSETS`).

Usage:
    python src/fast_models.py --seeds 42 43 --no-gbdt
    python src/fast_models.py --dataset synthetic --seeds 42 43 --skip-write
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier

try:
    from data_prep import (
        GENERIC_FAMILIES,
        NUMERIC_MAPPED_COLS,
        apply_cutoff_filter,
        collapse_exact_xy,
        dedup_rows_with_inverse,
        fit_transform_tfidf_permissions,
        load_clean_base,
        make_dedup_dataset,
    )
    from eval_utils import (
        BOOT_SEED,
        CANONICAL_BOOT_OFFSETS,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        point_metrics,
    )
except ImportError:  # pragma: no cover
    from src.data_prep import (
        GENERIC_FAMILIES,
        NUMERIC_MAPPED_COLS,
        apply_cutoff_filter,
        collapse_exact_xy,
        dedup_rows_with_inverse,
        fit_transform_tfidf_permissions,
        load_clean_base,
        make_dedup_dataset,
    )
    from src.eval_utils import (
        BOOT_SEED,
        CANONICAL_BOOT_OFFSETS,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        point_metrics,
    )

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
DIAG_DIR = RESULTS_DIR / "diagnostics"
CACHE_DIR = RESULTS_DIR / "cache"
CUTOFF_YEAR = 2016
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(42, 52))
N_NUMERIC = len(NUMERIC_MAPPED_COLS)

FAST_MODEL_NAMES_BASE: tuple[str, ...] = (
    "ET200_u_exact_172",
    "ET200_u_p05_sel_mdi",
    "ET200_u_tfidf",
    "RF200_u_p05_tfidf",
    "KNN5_cos_perms_u",
)
FAST_BLEND_MEMBERS_BASE: tuple[str, ...] = (
    "ET200_u_p05_sel_mdi",
    "ET200_u_tfidf",
    "RF200_u_p05_tfidf",
    "KNN5_cos_perms_u",
)
XGB_MODEL_NAME = "XGB_u_exact_b64"
BLEND_MODEL_NAME = "FastDriftBlend"

_BASELINE_REF_MAP: dict[str, str] = {
    "ET200_u_exact_172": "ET18",
    "ET200_u_p05_sel_mdi": "ET18",
    "ET200_u_tfidf": "ET18",
    "RF200_u_p05_tfidf": "RF100",
    "KNN5_cos_perms_u": "ET18",
    "XGB_u_exact_b64": "XGBoost",
    "FastDriftBlend": "RF100",
}

_COMPARISON_COLS: tuple[str, ...] = (
    "regime",
    "window",
    "model",
    "baseline_model",
    "acc_pct",
    "base_acc_pct",
    "acc_delta",
    "mf1_pct",
    "base_mf1_pct",
    "mf1_delta",
    "excl_smsreg_pct",
    "base_excl_smsreg_pct",
    "excl_smsreg_delta",
    "fast_sec_per_seed",
    "base_sec_per_seed",
    "speedup_x",
)

_TIMING_COLS: tuple[str, ...] = (
    "regime",
    "seed",
    "model",
    "selector",
    "n_train_raw",
    "n_train_collapsed",
    "n_test_raw",
    "n_test_unique",
    "n_features_selected",
    "selector_sec",
    "fit_sec",
    "predict_sec",
    "total_sec",
)


def _round_or_nan(val: float, digits: int = 4) -> float:
    fval = float(val)
    return float("nan") if np.isnan(fval) else round(fval, digits)


def _remap_labels(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map labels to contiguous [0..K-1] and return (y_mapped, trained_classes)."""
    y_arr = np.asarray(y, dtype=np.int64)
    trained_classes = np.unique(y_arr).astype(np.int64)
    y_mapped = np.searchsorted(trained_classes, y_arr).astype(np.int64)
    return y_mapped, trained_classes


def _pad_and_normalize_proba(
    probs: np.ndarray,
    trained_classes: np.ndarray,
    n_classes: int,
    fallback_prior: np.ndarray | None = None,
) -> np.ndarray:
    """Scatter (N, K) probabilities into (N, n_classes) float64 and guard NaN/Inf/zero-sum rows."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    n_rows = probs_arr.shape[0]
    n_cls = int(n_classes)
    if n_rows == 0:
        return np.empty((0, n_cls), dtype=np.float64)

    out = np.zeros((n_rows, n_cls), dtype=np.float64)
    if trained_classes.size > 0:
        out[:, trained_classes] = probs_arr

    row_sums = out.sum(axis=1)
    bad = (~np.all(np.isfinite(out), axis=1)) | (~np.isfinite(row_sums)) | (row_sums <= 0.0)
    if np.any(bad):
        if fallback_prior is not None and fallback_prior.shape == (n_cls,) and fallback_prior.sum() > 0:
            fill = fallback_prior / float(fallback_prior.sum())
        else:
            fill = np.zeros(n_cls, dtype=np.float64)
            if trained_classes.size > 0:
                fill[trained_classes] = 1.0 / float(trained_classes.size)
            else:
                fill[:] = 1.0 / float(n_cls)
        out[bad] = fill

    good = ~bad
    if np.any(good):
        out[good] = out[good] / row_sums[good, None]
    return out


def _class_prior(y: np.ndarray, n_classes: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Compute empirical class prior over [0..n_classes-1]."""
    y_arr = np.asarray(y, dtype=np.int64)
    if y_arr.size == 0 or n_classes <= 0:
        return np.full(max(0, n_classes), 1.0 / max(1, n_classes), dtype=np.float64)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    counts = np.bincount(y_arr, weights=w, minlength=int(n_classes)).astype(np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return np.full(int(n_classes), 1.0 / float(n_classes), dtype=np.float64)
    return counts / total


def _apply_importance_threshold(importances: np.ndarray, threshold: str | float) -> np.ndarray:
    """Convert MDI importances and threshold specification to a non-empty boolean mask."""
    imp = np.asarray(importances, dtype=np.float64)
    if imp.size == 0:
        return np.empty(0, dtype=bool)
    if isinstance(threshold, str):
        t_str = threshold.strip().lower()
        if t_str == "median":
            cutoff = float(np.median(imp))
        elif t_str == "mean":
            cutoff = float(np.mean(imp))
        elif t_str.startswith("q"):
            q = float(t_str[1:])
            if not (0.0 <= q <= 100.0):
                raise ValueError(f"Quantile threshold must be in [0, 100], got {threshold!r}")
            cutoff = float(np.percentile(imp, q))
        else:
            cutoff = float(t_str)
    else:
        cutoff = float(threshold)

    mask = imp >= cutoff
    if not np.any(mask):
        mask = np.zeros_like(imp, dtype=bool)
        mask[int(np.argmax(imp))] = True
    return mask


def _selection_cache_path(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    seed: int,
    method: str,
    threshold: str | float,
    weight_power: float,
    sample_weight: np.ndarray | None,
) -> Path:
    sw_sig: dict[str, Any] | None = None
    if sample_weight is not None:
        sw_arr = np.ascontiguousarray(sample_weight, dtype=np.float64)
        sw_sig = {
            "sha256": hashlib.sha256(sw_arr).hexdigest(),
            "shape": list(sw_arr.shape),
            "dtype": str(sw_arr.dtype),
        }
    payload = {
        "x_sha256": hashlib.sha256(X_arr).hexdigest(),
        "x_shape": list(X_arr.shape),
        "x_dtype": str(X_arr.dtype),
        "y_sha256": hashlib.sha256(y_arr).hexdigest(),
        "y_shape": list(y_arr.shape),
        "y_dtype": str(y_arr.dtype),
        "seed": int(seed),
        "method": method,
        "threshold": str(threshold),
        "weight_power": float(weight_power),
        "sample_weight": sw_sig,
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    return CACHE_DIR / f"fast_sel_{key}.npz"


def select_features_fast(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    method: str = "mdi_et100",
    threshold: str | float = "median",
    use_cache: bool = True,
    n_jobs: int = -1,
    sample_weight: np.ndarray | None = None,
    weight_power: float = 0.5,
) -> np.ndarray:
    """Select features using collapsed MDI ExtraTrees, collapsed RFECV, or all features.

    Caches the resulting boolean mask under `results/cache/fast_sel_<key>.npz` when
    `use_cache=True`. Guarantees at least one selected feature whenever `X_tr.shape[1] > 0`.
    """
    X_arr = np.ascontiguousarray(X_tr, dtype=np.float32)
    y_arr = np.ascontiguousarray(y_tr, dtype=np.int64)
    if X_arr.ndim != 2:
        raise ValueError(f"X_tr must be 2D, got shape {X_arr.shape}")
    if y_arr.shape != (X_arr.shape[0],):
        raise ValueError(f"y_tr shape {y_arr.shape} does not match X_tr rows ({X_arr.shape[0]})")

    n_features = X_arr.shape[1]
    method_norm = str(method).strip().lower()
    if method_norm == "none":
        return np.ones(n_features, dtype=bool)
    if method_norm not in ("mdi_et100", "rfecv_u"):
        raise ValueError(f"Unsupported selector method {method!r}; expected 'mdi_et100', 'rfecv_u', or 'none'.")
    if n_features == 0 or X_arr.shape[0] == 0:
        return np.ones(n_features, dtype=bool)
    if sample_weight is not None:
        sw_arr = np.asarray(sample_weight, dtype=np.float64)
        if sw_arr.shape != (X_arr.shape[0],):
            raise ValueError(f"sample_weight shape {sw_arr.shape} does not match X_tr rows ({X_arr.shape[0]})")
    else:
        sw_arr = None

    cache_path = _selection_cache_path(
        X_arr, y_arr, seed=seed, method=method_norm, threshold=threshold,
        weight_power=weight_power, sample_weight=sw_arr,
    )
    if use_cache and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            mask = np.asarray(cached["support_"], dtype=bool)
            if mask.shape == (n_features,) and np.any(mask):
                return mask

    if method_norm == "mdi_et100":
        if sw_arr is None:
            X_fit, y_fit, w_fit = collapse_exact_xy(
                X_arr, y_arr, weight_power=weight_power, normalize_weights=True,
            )
        else:
            X_fit, y_fit, w_fit = X_arr, y_arr, sw_arr
        et = ExtraTreesClassifier(n_estimators=100, random_state=int(seed), n_jobs=n_jobs)
        et.fit(X_fit, y_fit, sample_weight=w_fit)
        mask = _apply_importance_threshold(et.feature_importances_, threshold)
    else:  # rfecv_u
        X_u, y_u, _ = collapse_exact_xy(X_arr, y_arr, weight_power=1.0, normalize_weights=False)
        _, cls_counts = np.unique(y_u, return_counts=True)
        min_cnt = int(cls_counts.min()) if cls_counts.size > 0 else 0
        if min_cnt >= 2:
            n_splits = min(3, min_cnt)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            est = RandomForestClassifier(n_estimators=50, random_state=int(seed), n_jobs=n_jobs)
            rfecv = RFECV(estimator=est, step=15, cv=cv, scoring="accuracy", n_jobs=1)
            rfecv.fit(X_u, y_u)
            mask = np.asarray(rfecv.support_, dtype=bool)
            if not np.any(mask):
                mask = select_features_fast(
                    X_arr, y_arr, seed=seed, method="mdi_et100", threshold=threshold,
                    use_cache=False, n_jobs=n_jobs, sample_weight=sw_arr, weight_power=weight_power,
                )
        else:
            mask = select_features_fast(
                X_arr, y_arr, seed=seed, method="mdi_et100", threshold=threshold,
                use_cache=False, n_jobs=n_jobs, sample_weight=sw_arr, weight_power=weight_power,
            )

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp_path, support_=np.asarray(mask, dtype=bool))
        os.replace(tmp_path, cache_path)

    return mask


def _predict_single_class_proba(n_rows: int, cls_idx: int, n_classes: int) -> np.ndarray:
    out = np.zeros((n_rows, int(n_classes)), dtype=np.float64)
    if n_rows > 0:
        out[:, int(cls_idx)] = 1.0
    return out


def _fit_and_predict_classifier(
    clf: Any,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval_u: np.ndarray,
    eval_inv: np.ndarray,
    n_classes: int,
    sample_weight: np.ndarray | None = None,
    fallback_prior: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Fit `clf` on remapped labels and predict full (N_eval, n_classes) proba via unique rows."""
    y_m, trained_classes = _remap_labels(y_fit)
    t0 = time.perf_counter()
    if trained_classes.size == 1:
        fit_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = _predict_single_class_proba(eval_inv.shape[0], int(trained_classes[0]), n_classes)
        pred_sec = time.perf_counter() - t1
        return probs, fit_sec, pred_sec

    if sample_weight is not None:
        clf.fit(X_fit, y_m, sample_weight=sample_weight)
    else:
        clf.fit(X_fit, y_m)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    if X_eval_u.shape[0] == 0:
        probs = np.empty((0, int(n_classes)), dtype=np.float64)
    else:
        p_u = clf.predict_proba(X_eval_u)
        p_u_full = _pad_and_normalize_proba(p_u, trained_classes, n_classes, fallback_prior=fallback_prior)
        probs = p_u_full[eval_inv]
    pred_sec = time.perf_counter() - t1
    return probs, fit_sec, pred_sec


def _fit_and_predict_knn_cosine(
    P_tr_u: np.ndarray,
    y_tr_u: np.ndarray,
    P_te_u: np.ndarray,
    te_inv: np.ndarray,
    n_classes: int,
    n_jobs: int,
    fallback_prior: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Fit Cosine kNN on non-zero binary permission rows and guard zero-norm rows cleanly."""
    t0 = time.perf_counter()
    tr_norms = np.linalg.norm(P_tr_u, axis=1)
    nz_tr = tr_norms > 0.0
    P_tr_nz = P_tr_u[nz_tr]
    y_tr_nz = y_tr_u[nz_tr]

    if P_tr_nz.shape[0] == 0:
        fit_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = np.broadcast_to(fallback_prior[None, :], (te_inv.shape[0], int(n_classes))).copy()
        pred_sec = time.perf_counter() - t1
        return probs, fit_sec, pred_sec

    y_m, trained_classes = _remap_labels(y_tr_nz)
    if trained_classes.size == 1:
        fit_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = _predict_single_class_proba(te_inv.shape[0], int(trained_classes[0]), n_classes)
        pred_sec = time.perf_counter() - t1
        return probs, fit_sec, pred_sec

    k = min(5, int(P_tr_nz.shape[0]))
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance", n_jobs=n_jobs)
    knn.fit(P_tr_nz, y_m)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    if P_te_u.shape[0] == 0:
        probs = np.empty((0, int(n_classes)), dtype=np.float64)
    else:
        p_u_full = np.broadcast_to(fallback_prior[None, :], (P_te_u.shape[0], int(n_classes))).copy()
        te_norms = np.linalg.norm(P_te_u, axis=1)
        nz_te = te_norms > 0.0
        if np.any(nz_te):
            p_nz = knn.predict_proba(P_te_u[nz_te])
            p_u_full[nz_te] = _pad_and_normalize_proba(
                p_nz, trained_classes, n_classes, fallback_prior=fallback_prior,
            )
        probs = p_u_full[te_inv]
    pred_sec = time.perf_counter() - t1
    return probs, fit_sec, pred_sec


def _row_byte_keys_f32(X: np.ndarray) -> list[bytes]:
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    if X_c.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape {X_c.shape}")
    return [row.tobytes() for row in X_c]


def predict_with_exact_backoff(
    probs_unseen: np.ndarray,
    X_tr_base: np.ndarray,
    y_tr: np.ndarray,
    X_te_base: np.ndarray,
    n_classes: int,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend model probabilities with exact empirical train label distribution on seen vectors.

    For any test row whose exact float32 feature vector was seen in `X_tr_base`, returns
    `alpha * p_exact + (1 - alpha) * probs_unseen`. Unseen test rows are left unchanged.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    p_in = np.asarray(probs_unseen, dtype=np.float64)
    n_cls = int(n_classes)
    if p_in.ndim != 2 or p_in.shape[1] != n_cls:
        raise ValueError(f"probs_unseen must have shape (N, {n_cls}), got {p_in.shape}")
    if p_in.shape[0] != X_te_base.shape[0]:
        raise ValueError(
            f"probs_unseen rows ({p_in.shape[0]}) must match X_te_base rows ({X_te_base.shape[0]})"
        )
    if p_in.shape[0] == 0 or X_tr_base.shape[0] == 0:
        return p_in.copy()

    y_arr = np.asarray(y_tr, dtype=np.int64)
    if y_arr.shape != (X_tr_base.shape[0],):
        raise ValueError(f"y_tr shape {y_arr.shape} must match X_tr_base rows ({X_tr_base.shape[0]})")

    key_counts: dict[bytes, np.ndarray] = {}
    for key, cls in zip(_row_byte_keys_f32(X_tr_base), y_arr):
        cnt = key_counts.get(key)
        if cnt is None:
            cnt = np.zeros(n_cls, dtype=np.float64)
            key_counts[key] = cnt
        cnt[int(cls)] += 1.0

    a = float(alpha)
    out = p_in.copy()
    for i, key in enumerate(_row_byte_keys_f32(X_te_base)):
        cnt = key_counts.get(key)
        if cnt is not None:
            p_exact = cnt / float(cnt.sum())
            out[i] = a * p_exact + (1.0 - a) * p_in[i]
    return out


def _fit_predict_fast_suite_for_seed(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int,
    selector: str,
    include_gbdt: bool,
    use_cache: bool,
    n_jobs: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Fit all FastDrift models for one (split, seed) and return pooled test probabilities + timings."""
    X_u_p1, y_u_p1, w_p1 = collapse_exact_xy(X_tr, y_tr, weight_power=1.0, normalize_weights=False)
    X_u_p05, y_u_p05, w_p05 = collapse_exact_xy(X_tr, y_tr, weight_power=0.5, normalize_weights=True)
    X_te_u, te_inv = dedup_rows_with_inverse(X_te)
    raw_prior = _class_prior(y_u_p1, n_classes, weights=w_p1)

    t_sel = time.perf_counter()
    sel_mask = select_features_fast(
        X_tr, y_tr, seed=seed, method=selector, threshold="median",
        use_cache=use_cache, n_jobs=n_jobs, weight_power=0.5,
    )
    sel_sec = time.perf_counter() - t_sel
    n_sel = int(sel_mask.sum())

    probs_by_model: dict[str, np.ndarray] = {}
    timings: dict[str, dict[str, float]] = {}

    def _rec(name: str, fit_s: float, pred_s: float, s_sec: float = 0.0, n_feat: int | None = None) -> None:
        timings[name] = {
            "n_train_raw": float(X_tr.shape[0]),
            "n_train_collapsed": float(X_u_p1.shape[0]),
            "n_test_raw": float(X_te.shape[0]),
            "n_test_unique": float(X_te_u.shape[0]),
            "n_features_selected": float(X_tr.shape[1] if n_feat is None else n_feat),
            "selector_sec": s_sec,
            "fit_sec": fit_s,
            "predict_sec": pred_s,
            "total_sec": s_sec + fit_s + pred_s,
        }

    # 1. ET200_u_exact_172 (exact parity reference to raw fit)
    p, f_s, pr_s = _fit_and_predict_classifier(
        ExtraTreesClassifier(n_estimators=200, random_state=int(seed), n_jobs=n_jobs),
        X_u_p1, y_u_p1, X_te_u, te_inv, n_classes,
        sample_weight=w_p1, fallback_prior=raw_prior,
    )
    probs_by_model["ET200_u_exact_172"] = p
    _rec("ET200_u_exact_172", f_s, pr_s)

    # 2. ET200_u_p05_sel_mdi (primary speed + accuracy win)
    p, f_s, pr_s = _fit_and_predict_classifier(
        ExtraTreesClassifier(n_estimators=200, random_state=int(seed), n_jobs=n_jobs),
        X_u_p05[:, sel_mask], y_u_p05, X_te_u[:, sel_mask], te_inv, n_classes,
        sample_weight=w_p05, fallback_prior=raw_prior,
    )
    probs_by_model["ET200_u_p05_sel_mdi"] = p
    _rec("ET200_u_p05_sel_mdi", f_s, pr_s, s_sec=sel_sec, n_feat=n_sel)

    # Train-only TF-IDF transform computed once on collapsed train rows and unique test rows.
    n_num = min(N_NUMERIC, X_tr.shape[1])
    t_tf = time.perf_counter()
    X_u_p1_tf, [X_te_u_tf] = fit_transform_tfidf_permissions(X_u_p1, [X_te_u], n_numeric=n_num)
    X_u_p05_tf, _ = fit_transform_tfidf_permissions(X_u_p05, [], n_numeric=n_num)
    tf_sec = time.perf_counter() - t_tf

    # 3. ET200_u_tfidf (best excl_SMSreg)
    p, f_s, pr_s = _fit_and_predict_classifier(
        ExtraTreesClassifier(n_estimators=200, random_state=int(seed), n_jobs=n_jobs),
        X_u_p1_tf, y_u_p1, X_te_u_tf, te_inv, n_classes,
        sample_weight=w_p1, fallback_prior=raw_prior,
    )
    probs_by_model["ET200_u_tfidf"] = p
    _rec("ET200_u_tfidf", f_s + tf_sec * 0.5, pr_s)

    # 4. RF200_u_p05_tfidf
    p, f_s, pr_s = _fit_and_predict_classifier(
        RandomForestClassifier(n_estimators=200, random_state=int(seed), n_jobs=n_jobs),
        X_u_p05_tf, y_u_p05, X_te_u_tf, te_inv, n_classes,
        sample_weight=w_p05, fallback_prior=raw_prior,
    )
    probs_by_model["RF200_u_p05_tfidf"] = p
    _rec("RF200_u_p05_tfidf", f_s + tf_sec * 0.5, pr_s)

    # 5. KNN5_cos_perms_u (non-tree cosine similarity on binary permission columns)
    p, f_s, pr_s = _fit_and_predict_knn_cosine(
        X_u_p1[:, n_num:], y_u_p1, X_te_u[:, n_num:], te_inv, n_classes,
        n_jobs=n_jobs, fallback_prior=raw_prior,
    )
    probs_by_model["KNN5_cos_perms_u"] = p
    _rec("KNN5_cos_perms_u", f_s, pr_s, n_feat=max(0, X_tr.shape[1] - n_num))

    # 6. Optional XGB_u_exact_b64
    blend_members = list(FAST_BLEND_MEMBERS_BASE)
    if include_gbdt:
        import xgboost as xgb

        xgb_clf = xgb.XGBClassifier(
            n_estimators=100,
            max_bin=64,
            random_state=int(seed),
            n_jobs=n_jobs,
            tree_method="hist",
            eval_metric="mlogloss",
        )
        p, f_s, pr_s = _fit_and_predict_classifier(
            xgb_clf, X_u_p1, y_u_p1, X_te_u, te_inv, n_classes,
            sample_weight=w_p1, fallback_prior=raw_prior,
        )
        probs_by_model[XGB_MODEL_NAME] = p
        _rec(XGB_MODEL_NAME, f_s, pr_s)
        blend_members.append(XGB_MODEL_NAME)

    # 7. FastDriftBlend (soft-vote probability mean)
    t_b = time.perf_counter()
    if X_te.shape[0] == 0:
        blend_probs = np.empty((0, int(n_classes)), dtype=np.float64)
    else:
        blend_probs = np.mean([probs_by_model[m] for m in blend_members], axis=0)
        b_sums = blend_probs.sum(axis=1)
        valid_b = b_sums > 0.0
        if np.any(valid_b):
            blend_probs[valid_b] = blend_probs[valid_b] / b_sums[valid_b, None]
    probs_by_model[BLEND_MODEL_NAME] = blend_probs
    blend_sec = time.perf_counter() - t_b
    m_sel = sum(float(timings[m]["selector_sec"]) for m in blend_members if m in timings)
    m_fit = sum(float(timings[m]["fit_sec"]) for m in blend_members if m in timings)
    m_pred = sum(float(timings[m]["predict_sec"]) for m in blend_members if m in timings) + blend_sec
    _rec(BLEND_MODEL_NAME, m_fit, m_pred, s_sec=m_sel, n_feat=X_tr.shape[1])

    return probs_by_model, timings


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
    n_features_mean: float,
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
        "n_features_mean": _round_or_nan(n_features_mean, digits=2),
    }


def _evaluate_temporal_regime(
    regime_name: str,
    df_reg: pd.DataFrame,
    feature_cols: list[str],
    kept_fams: list[str],
    seeds: list[int],
    selector: str,
    include_gbdt: bool,
    use_cache: bool,
    n_jobs: int,
    windows_spec: list[str],
    boot_offset_base: int,
    per_window_offsets: bool,
    timing_records: list[dict[str, Any]],
    include_timing: bool,
) -> list[dict[str, Any]]:
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    n_classes = len(kept_fams)
    tr_df = df_reg[df_reg["_h_year"] <= CUTOFF_YEAR]
    te_df = df_reg[df_reg["_h_year"] > CUTOFF_YEAR]
    X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
    y_tr = np.array([fam_to_idx[f] for f in tr_df["MalFamily"]], dtype=np.int64)
    X_te = te_df[feature_cols].to_numpy(dtype=np.float32)
    y_te = np.array([fam_to_idx[f] for f in te_df["MalFamily"]], dtype=np.int64)
    dates_te = te_df["_h_str"].to_numpy()
    train_maj_cls = int(np.bincount(y_tr, minlength=n_classes).argmax())

    mask_map: dict[str, np.ndarray] = {
        "2017": (te_df["_h_window"] == "2017").to_numpy(),
        "2018": (te_df["_h_window"] == "2018").to_numpy(),
        "2019-2020": (te_df["_h_window"] == "2019-2020").to_numpy(),
        "2018_excl_6_15_2018": ((te_df["_h_window"] == "2018") & (te_df["_h_str"] != "6/15/2018")).to_numpy(),
        "POOLED_2017_2020": np.ones(len(te_df), dtype=bool),
        "POOLED_2017_2020_excl_6_15_2018": (te_df["_h_str"] != "6/15/2018").to_numpy(),
        "POOLED_2017_2020_excl_SMSreg": (te_df["MalFamily"] != "SMSreg").to_numpy(),
    }

    model_names = list(FAST_MODEL_NAMES_BASE)
    if include_gbdt:
        model_names.append(XGB_MODEL_NAME)
    model_names.append(BLEND_MODEL_NAME)

    pooled_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    feat_counts: dict[str, list[float]] = {m: [] for m in model_names}

    for seed in seeds:
        probs_map, t_map = _fit_predict_fast_suite_for_seed(
            X_tr, y_tr, X_te, n_classes=n_classes, seed=seed,
            selector=selector, include_gbdt=include_gbdt, use_cache=use_cache, n_jobs=n_jobs,
        )
        for m in model_names:
            pooled_preds[m].append(probs_map[m].argmax(axis=1).astype(np.int64))
            tm = t_map[m]
            feat_counts[m].append(tm["n_features_selected"])
            timing_records.append({
                "regime": regime_name,
                "seed": int(seed),
                "model": m,
                "selector": selector,
                "n_train_raw": int(tm["n_train_raw"]),
                "n_train_collapsed": int(tm["n_train_collapsed"]),
                "n_test_raw": int(tm["n_test_raw"]),
                "n_test_unique": int(tm["n_test_unique"]),
                "n_features_selected": int(tm["n_features_selected"]),
                "selector_sec": round(tm["selector_sec"], 4) if include_timing else float("nan"),
                "fit_sec": round(tm["fit_sec"], 4) if include_timing else float("nan"),
                "predict_sec": round(tm["predict_sec"], 4) if include_timing else float("nan"),
                "total_sec": round(tm["total_sec"], 4) if include_timing else float("nan"),
            })

    out_rows: list[dict[str, Any]] = []
    for wn in windows_spec:
        wmask = mask_map[wn]
        if not np.any(wmask):
            continue
        yw = y_te[wmask]
        pres = np.unique(yw).astype(np.int64)
        n_w = len(yw)
        boot_offset = CANONICAL_BOOT_OFFSETS.get(wn, boot_offset_base) if per_window_offsets else boot_offset_base
        date_bw, n_dates_w = build_date_cluster_boot_weights(dates_te[wmask], BOOT_SEED + boot_offset)

        maj_pt = 100.0 * float(np.bincount(yw, minlength=n_classes).max() / n_w)
        tr_maj_pt = 100.0 * float((yw == train_maj_cls).mean())
        preds_for_win = {
            f"{m}__s{s_i}": pooled_preds[m][s_i][wmask]
            for m in model_names
            for s_i in range(len(seeds))
        }
        dbo, maj_db, tr_maj_db = bootstrap_from_weights(
            yw, preds_for_win, n_classes, pres, date_bw, train_maj_cls=train_maj_cls,
        )
        maj_ci = np.percentile(maj_db, [2.5, 97.5])
        tr_maj_ci = np.percentile(tr_maj_db, [2.5, 97.5])

        for m in model_names:
            pts = [point_metrics(yw, pooled_preds[m][s_i][wmask], n_classes, pres) for s_i in range(len(seeds))]
            boot_list = [dbo[f"{m}__s{s_i}"] for s_i in range(len(seeds))]
            out_rows.append(
                _make_metrics_record(
                    regime=regime_name,
                    window=wn,
                    model=m,
                    n_rows=n_w,
                    n_present_fams=int(len(pres)),
                    n_unique_dates=n_dates_w,
                    agg=aggregate_seed_and_boot_metrics(pts, boot_list, round_digits=4),
                    test_maj_acc=maj_pt,
                    test_maj_ci=maj_ci,
                    train_maj_acc=tr_maj_pt,
                    train_maj_ci=tr_maj_ci,
                    n_features_mean=float(np.mean(feat_counts[m])),
                )
            )
    return out_rows


def _evaluate_random_regime(
    regime_name: str,
    window_name: str,
    df_reg: pd.DataFrame,
    feature_cols: list[str],
    kept_fams: list[str],
    seeds: list[int],
    selector: str,
    include_gbdt: bool,
    use_cache: bool,
    n_jobs: int,
    boot_offset: int,
    timing_records: list[dict[str, Any]],
    include_timing: bool,
) -> list[dict[str, Any]]:
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    n_classes = len(kept_fams)
    X_all = df_reg[feature_cols].to_numpy(dtype=np.float32)
    y_all = np.array([fam_to_idx[f] for f in df_reg["MalFamily"]], dtype=np.int64)
    all_labels = np.arange(n_classes, dtype=np.int64)
    date_mult, date_inv, _ = build_shared_date_cluster_mult(df_reg["_h_str"].to_numpy(), BOOT_SEED + boot_offset)

    model_names = list(FAST_MODEL_NAMES_BASE)
    if include_gbdt:
        model_names.append(XGB_MODEL_NAME)
    model_names.append(BLEND_MODEL_NAME)

    pts_map: dict[str, list[tuple[float, float, float, float, float]]] = {m: [] for m in model_names}
    boot_map: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    feat_counts: dict[str, list[float]] = {m: [] for m in model_names}
    maj_pts: list[float] = []
    tr_maj_pts: list[float] = []
    maj_boots: list[np.ndarray] = []
    tr_maj_boots: list[np.ndarray] = []
    n_dates_list: list[int] = []
    n_rows_last = 0

    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=int(seed))
        tr_idx, te_idx = next(sss.split(X_all, y_all))
        X_tr, X_te = X_all[tr_idx], X_all[te_idx]
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]
        n_rows_last = len(y_te)
        n_dates_list.append(int(df_reg["_h_str"].iloc[te_idx].nunique()))
        train_maj_cls = int(np.bincount(y_tr, minlength=n_classes).argmax())

        probs_map, t_map = _fit_predict_fast_suite_for_seed(
            X_tr, y_tr, X_te, n_classes=n_classes, seed=seed,
            selector=selector, include_gbdt=include_gbdt, use_cache=use_cache, n_jobs=n_jobs,
        )
        preds_dict: dict[str, np.ndarray] = {}
        for m in model_names:
            yp = probs_map[m].argmax(axis=1).astype(np.int64)
            preds_dict[m] = yp
            pts_map[m].append(point_metrics(y_te, yp, n_classes, all_labels))
            tm = t_map[m]
            feat_counts[m].append(tm["n_features_selected"])
            timing_records.append({
                "regime": regime_name,
                "seed": int(seed),
                "model": m,
                "selector": selector,
                "n_train_raw": int(tm["n_train_raw"]),
                "n_train_collapsed": int(tm["n_train_collapsed"]),
                "n_test_raw": int(tm["n_test_raw"]),
                "n_test_unique": int(tm["n_test_unique"]),
                "n_features_selected": int(tm["n_features_selected"]),
                "selector_sec": round(tm["selector_sec"], 4) if include_timing else float("nan"),
                "fit_sec": round(tm["fit_sec"], 4) if include_timing else float("nan"),
                "predict_sec": round(tm["predict_sec"], 4) if include_timing else float("nan"),
                "total_sec": round(tm["total_sec"], 4) if include_timing else float("nan"),
            })

        maj_pts.append(pts_map[model_names[0]][-1][4])
        tr_maj_pts.append(100.0 * float((y_te == train_maj_cls).mean()))
        dbw = date_mult[:, date_inv[te_idx]]
        dbo, dmb, tr_dmb = bootstrap_from_weights(y_te, preds_dict, n_classes, all_labels, dbw, train_maj_cls)
        maj_boots.append(dmb)
        tr_maj_boots.append(tr_dmb)
        for m in model_names:
            boot_map[m].append(dbo[m])

    maj_ci = np.percentile(np.mean(maj_boots, axis=0), [2.5, 97.5])
    tr_maj_ci = np.percentile(np.mean(tr_maj_boots, axis=0), [2.5, 97.5])
    n_dates_avg = int(round(float(np.mean(n_dates_list))))
    maj_mean = float(np.mean(maj_pts))
    tr_maj_mean = float(np.mean(tr_maj_pts))

    out_rows: list[dict[str, Any]] = []
    for m in model_names:
        out_rows.append(
            _make_metrics_record(
                regime=regime_name,
                window=window_name,
                model=m,
                n_rows=n_rows_last,
                n_present_fams=n_classes,
                n_unique_dates=n_dates_avg,
                agg=aggregate_seed_and_boot_metrics(pts_map[m], boot_map[m], round_digits=4),
                test_maj_acc=maj_mean,
                test_maj_ci=maj_ci,
                train_maj_acc=tr_maj_mean,
                train_maj_ci=tr_maj_ci,
                n_features_mean=float(np.mean(feat_counts[m])),
            )
        )
    return out_rows


def _parse_baseline_regime_sec_per_seed(run_log_path: Path) -> dict[str, float]:
    """Parse per-seed regime timings from `results/diagnostics/run_log.txt` when present."""
    if not run_log_path.exists():
        return {}
    text = run_log_path.read_text(encoding="utf-8", errors="ignore")
    n_seeds = 10
    m_seeds = re.search(r"Seeds:\s*\[.*?\]\s*\(n=(\d+)\)", text)
    if m_seeds:
        n_seeds = max(1, int(m_seeds.group(1)))

    out: dict[str, float] = {}
    patterns = {
        "temporal_le2016": r"\[2\]\s+Temporal <=2016.*?:\s*([0-9.]+)s",
        "random_70_30": r"\[3\]\s+Random 70/30.*?:\s*([0-9.]+)s",
        "dedup_random_70_30": r"\[4\]\s+Dedup Random.*?:\s*([0-9.]+)s",
    }
    for regime, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[regime] = float(m.group(1)) / float(n_seeds)
    return out


def _build_comparison_df(
    metrics_df: pd.DataFrame,
    timing_df: pd.DataFrame,
    dataset: str,
    tables_dir: Path,
    include_timing: bool,
) -> pd.DataFrame:
    """Compare fast models against baseline `metrics_summary.csv` when running on KronoDroid."""
    if dataset != "kronodroid":
        return pd.DataFrame(columns=list(_COMPARISON_COLS))

    base_path = tables_dir / "metrics_summary.csv"
    if not base_path.exists():
        base_path = TABLES_DIR / "metrics_summary.csv"
    if not base_path.exists():
        return pd.DataFrame(columns=list(_COMPARISON_COLS))

    base_df = pd.read_csv(base_path)
    base_sec_map = _parse_baseline_regime_sec_per_seed(DIAG_DIR / "run_log.txt") if include_timing else {}

    def _lookup(df: pd.DataFrame, regime: str, window: str, model: str, col: str) -> float:
        sub = df[(df["regime"] == regime) & (df["window"] == window) & (df["model"] == model)]
        if sub.empty:
            return float("nan")
        return float(sub.iloc[0][col])

    pairs = [
        ("temporal_le2016", "POOLED_2017_2020"),
        ("random_70_30", "all_67_families"),
        ("dedup_random_70_30", "all_66_families"),
        ("dedup_temporal_le2016", "POOLED_2017_2020"),
    ]
    rows: list[dict[str, Any]] = []
    for regime, window in pairs:
        sub_fast = metrics_df[(metrics_df["regime"] == regime) & (metrics_df["window"] == window)]
        if sub_fast.empty:
            continue
        for _, frow in sub_fast.iterrows():
            mname = str(frow["model"])
            ref_m = _BASELINE_REF_MAP.get(mname, "ET18")
            base_acc = _lookup(base_df, regime, window, ref_m, "acc_mean")
            base_mf1 = _lookup(base_df, regime, window, ref_m, "mf1_present_mean")
            if np.isnan(base_acc) and ref_m != "ET18":
                ref_m = "ET18"
                base_acc = _lookup(base_df, regime, window, ref_m, "acc_mean")
                base_mf1 = _lookup(base_df, regime, window, ref_m, "mf1_present_mean")

            acc_pct = float(frow["acc_mean"])
            mf1_pct = float(frow["mf1_present_mean"])
            if regime == "temporal_le2016":
                excl_pct = _lookup(metrics_df, regime, "POOLED_2017_2020_excl_SMSreg", mname, "acc_mean")
                base_excl_pct = _lookup(base_df, regime, "POOLED_2017_2020_excl_SMSreg", ref_m, "acc_mean")
            else:
                excl_pct = float("nan")
                base_excl_pct = float("nan")

            fast_sec = float("nan")
            base_sec = float("nan")
            speedup = float("nan")
            if include_timing and not timing_df.empty:
                tsub = timing_df[(timing_df["regime"] == regime) & (timing_df["model"] == mname)]
                if not tsub.empty and np.isfinite(tsub["total_sec"]).any():
                    fast_sec = float(tsub["total_sec"].mean())
                if regime in base_sec_map and np.isfinite(fast_sec) and fast_sec > 0.0:
                    # Run log regime totals sum all 5 baseline models + shared RFECV per seed.
                    base_sec = float(base_sec_map[regime])
                    speedup = base_sec / fast_sec

            rows.append({
                "regime": regime,
                "window": window,
                "model": mname,
                "baseline_model": ref_m,
                "acc_pct": _round_or_nan(acc_pct),
                "base_acc_pct": _round_or_nan(base_acc),
                "acc_delta": _round_or_nan(acc_pct - base_acc),
                "mf1_pct": _round_or_nan(mf1_pct),
                "base_mf1_pct": _round_or_nan(base_mf1),
                "mf1_delta": _round_or_nan(mf1_pct - base_mf1),
                "excl_smsreg_pct": _round_or_nan(excl_pct),
                "base_excl_smsreg_pct": _round_or_nan(base_excl_pct),
                "excl_smsreg_delta": _round_or_nan(excl_pct - base_excl_pct),
                "fast_sec_per_seed": _round_or_nan(fast_sec, digits=3),
                "base_sec_per_seed": _round_or_nan(base_sec, digits=3),
                "speedup_x": _round_or_nan(speedup, digits=2),
            })

    return pd.DataFrame(rows, columns=list(_COMPARISON_COLS))


def _load_dataset(dataset: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    ds = str(dataset).strip().lower()
    if ds == "kronodroid":
        df_base, feature_cols = load_clean_base()
        df_shared, kept_fams = apply_cutoff_filter(df_base, CUTOFF_YEAR)
        return df_shared, feature_cols, kept_fams
    if ds == "synthetic":
        base_str = str(BASE_DIR)
        if base_str not in sys.path:
            sys.path.insert(0, base_str)
        from tests.synthetic_fixtures import make_synthetic_kronodroid_frame

        return make_synthetic_kronodroid_frame(seed=42)
    raise ValueError(f"Unsupported dataset {dataset!r}; expected 'kronodroid' or 'synthetic'.")


def run_fast_benchmark(
    dataset: str = "kronodroid",
    seeds: Sequence[int] | None = None,
    selector: str = "mdi_et100",
    include_gbdt: bool = True,
    use_cache: bool = True,
    n_jobs: int = -1,
    write_outputs: bool = True,
    tables_dir: Path = TABLES_DIR,
    include_timing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the FastDrift benchmark suite across all 5 evaluation regimes."""
    seed_list = [int(s) for s in (DEFAULT_SEEDS if seeds is None else seeds)]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed.")

    t_all = time.perf_counter()
    print(
        f"[fast_models] Loading dataset={dataset} | seeds={seed_list} | selector={selector} "
        f"| include_gbdt={include_gbdt} | use_cache={use_cache}",
        flush=True,
    )
    df_shared, feature_cols, kept_fams = _load_dataset(dataset)
    n_classes = len(kept_fams)

    metrics_records: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []

    # 1. Temporal <=2016 (7 windows matching benchmark.py)
    t0 = time.perf_counter()
    temp_windows = [
        "2017",
        "2018",
        "2019-2020",
        "2018_excl_6_15_2018",
        "POOLED_2017_2020",
        "POOLED_2017_2020_excl_6_15_2018",
        "POOLED_2017_2020_excl_SMSreg",
    ]
    metrics_records.extend(
        _evaluate_temporal_regime(
            regime_name="temporal_le2016",
            df_reg=df_shared,
            feature_cols=feature_cols,
            kept_fams=kept_fams,
            seeds=seed_list,
            selector=selector,
            include_gbdt=include_gbdt,
            use_cache=use_cache,
            n_jobs=n_jobs,
            windows_spec=temp_windows,
            boot_offset_base=CANONICAL_BOOT_OFFSETS["temporal_le2016"],
            per_window_offsets=True,
            timing_records=timing_records,
            include_timing=include_timing,
        )
    )
    print(f"[fast_models] Done temporal_le2016 ({time.perf_counter() - t0:.2f}s)", flush=True)

    # 2. Random 70/30
    t0 = time.perf_counter()
    rand_win = "all_67_families" if n_classes == 67 else f"all_{n_classes}_families"
    metrics_records.extend(
        _evaluate_random_regime(
            regime_name="random_70_30",
            window_name=rand_win,
            df_reg=df_shared,
            feature_cols=feature_cols,
            kept_fams=kept_fams,
            seeds=seed_list,
            selector=selector,
            include_gbdt=include_gbdt,
            use_cache=use_cache,
            n_jobs=n_jobs,
            boot_offset=CANONICAL_BOOT_OFFSETS["random_70_30"],
            timing_records=timing_records,
            include_timing=include_timing,
        )
    )
    print(f"[fast_models] Done random_70_30 ({time.perf_counter() - t0:.2f}s)", flush=True)

    # 3. Dedup Random 70/30
    t0 = time.perf_counter()
    df_dedup, kept_dedup, _ = make_dedup_dataset(df_shared, feature_cols, CUTOFF_YEAR)
    n_classes_dedup = len(kept_dedup)
    dedup_rand_win = "all_66_families" if n_classes_dedup == 66 else f"all_{n_classes_dedup}_families"
    metrics_records.extend(
        _evaluate_random_regime(
            regime_name="dedup_random_70_30",
            window_name=dedup_rand_win,
            df_reg=df_dedup,
            feature_cols=feature_cols,
            kept_fams=kept_dedup,
            seeds=seed_list,
            selector=selector,
            include_gbdt=include_gbdt,
            use_cache=use_cache,
            n_jobs=n_jobs,
            boot_offset=CANONICAL_BOOT_OFFSETS["dedup_random_70_30"],
            timing_records=timing_records,
            include_timing=include_timing,
        )
    )
    print(f"[fast_models] Done dedup_random_70_30 ({time.perf_counter() - t0:.2f}s)", flush=True)

    # 4. Dedup Temporal <=2016
    t0 = time.perf_counter()
    metrics_records.extend(
        _evaluate_temporal_regime(
            regime_name="dedup_temporal_le2016",
            df_reg=df_dedup,
            feature_cols=feature_cols,
            kept_fams=kept_dedup,
            seeds=seed_list,
            selector=selector,
            include_gbdt=include_gbdt,
            use_cache=use_cache,
            n_jobs=n_jobs,
            windows_spec=["POOLED_2017_2020"],
            boot_offset_base=CANONICAL_BOOT_OFFSETS["dedup_temporal_le2016"],
            per_window_offsets=False,
            timing_records=timing_records,
            include_timing=include_timing,
        )
    )
    print(f"[fast_models] Done dedup_temporal_le2016 ({time.perf_counter() - t0:.2f}s)", flush=True)

    # 5. Non-generic temporal (63 families on real KronoDroid)
    t0 = time.perf_counter()
    df_ng = df_shared[~df_shared["MalFamily"].isin(GENERIC_FAMILIES)].copy().reset_index(drop=True)
    kept_ng = sorted(df_ng["MalFamily"].unique().tolist())
    ng_windows = [
        "2017",
        "2018",
        "2019-2020",
        "POOLED_2017_2020",
        "POOLED_2017_2020_excl_6_15_2018",
        "POOLED_2017_2020_excl_SMSreg",
    ]
    metrics_records.extend(
        _evaluate_temporal_regime(
            regime_name="non_generic_63",
            df_reg=df_ng,
            feature_cols=feature_cols,
            kept_fams=kept_ng,
            seeds=seed_list,
            selector=selector,
            include_gbdt=include_gbdt,
            use_cache=use_cache,
            n_jobs=n_jobs,
            windows_spec=ng_windows,
            boot_offset_base=CANONICAL_BOOT_OFFSETS["non_generic_63"],
            per_window_offsets=False,
            timing_records=timing_records,
            include_timing=include_timing,
        )
    )
    print(f"[fast_models] Done non_generic_63 ({time.perf_counter() - t0:.2f}s)", flush=True)

    metrics_df = pd.DataFrame(metrics_records)
    timing_df = pd.DataFrame(timing_records, columns=list(_TIMING_COLS))
    comparison_df = _build_comparison_df(
        metrics_df, timing_df, dataset=dataset, tables_dir=Path(tables_dir), include_timing=include_timing,
    )

    if write_outputs:
        out_dir = Path(tables_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(out_dir / "fast_metrics_summary.csv", index=False)
        timing_df.to_csv(out_dir / "fast_timing_log.csv", index=False)
        comparison_df.to_csv(out_dir / "fast_vs_baseline_comparison.csv", index=False)
        print(f"[fast_models] Wrote CSV outputs to {out_dir}", flush=True)

    print(
        f"[fast_models] Total elapsed: {time.perf_counter() - t_all:.2f}s "
        f"| metrics={len(metrics_df)} rows | timing={len(timing_df)} rows",
        flush=True,
    )
    return metrics_df, timing_df, comparison_df


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FastDrift compressed model benchmark.")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
        help="Random seeds to evaluate (default: 42..51).",
    )
    parser.add_argument(
        "--selector", choices=["mdi_et100", "rfecv_u", "none"], default="mdi_et100",
        help="Fast feature selector method (default: mdi_et100).",
    )
    parser.add_argument(
        "--no-gbdt", action="store_true",
        help="Exclude XGB_u_exact_b64 for a faster tree + Cosine-kNN run.",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Disable disk caching of feature selection masks under results/cache/.",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1,
        help="Parallelism passed to tree/kNN/XGB estimators (default: -1).",
    )
    parser.add_argument(
        "--skip-write", action="store_true",
        help="Run benchmark without writing CSV outputs to results/tables/.",
    )
    parser.add_argument(
        "--no-timing-diff", action="store_true",
        help="Omit volatile wall-clock seconds in timing/comparison tables.",
    )
    parser.add_argument(
        "--dataset", choices=["kronodroid", "synthetic"], default="kronodroid",
        help="Dataset source (default: kronodroid).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    metrics_df, _, _ = run_fast_benchmark(
        dataset=args.dataset,
        seeds=args.seeds,
        selector=args.selector,
        include_gbdt=not args.no_gbdt,
        use_cache=not args.no_cache,
        n_jobs=args.n_jobs,
        write_outputs=not args.skip_write,
        tables_dir=TABLES_DIR,
        include_timing=not args.no_timing_diff,
    )
    summary = metrics_df[
        (metrics_df["regime"] == "temporal_le2016")
        & (metrics_df["window"].isin(["POOLED_2017_2020", "POOLED_2017_2020_excl_SMSreg"]))
    ][["window", "model", "acc_mean", "acc_std", "mf1_present_mean", "n_features_mean"]]
    if not summary.empty:
        print("\n=== Temporal <=2016 Summary ===")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

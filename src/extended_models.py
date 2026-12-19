"""Extended drift-resilient modeling, probability calibration, rejection/AURC, Top-k, and AUT benchmark.

Evaluates variance-stabilized, regularized, linear, time-ordered CV-tuned, feature-engineered,
sample-weighted, and non-generic (63-family) models alongside probability calibration
(Temperature Scaling & OOF Sigmoid), AURC / coverage-matched rejection, Top-k vs. train-prior,
and window-weighted Area Under Time (AUT) with paired date-clustered 95% CIs.

Usage:
    python src/extended_models.py
    python src/extended_models.py --seeds 42 --skip-write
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
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

try:
    from benchmark import (
        CUTOFF_YEAR,
        RESULTS_DIR,
        SEEDS,
        TABLES_DIR,
        fit_rfecv_only,
    )
    from data_prep import (
        ENGINEERED_RATIO_COLS,
        GENERIC_FAMILIES,
        add_engineered_features,
        apply_cutoff_filter,
        collapse_exact_xy,
        compute_inverse_duplicate_weights,
        compute_temporal_recency_weights,
        dedup_rows_with_inverse,
        load_clean_base,
        make_dedup_dataset,
        row_bytes_keys,
    )
    from eval_utils import (
        BOOT_SEED,
        CANONICAL_BOOT_OFFSETS,
        N_BOOT,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        get_expanding_temporal_splits,
        point_metrics,
    )
except ImportError:  # pragma: no cover
    from src.benchmark import (
        CUTOFF_YEAR,
        RESULTS_DIR,
        SEEDS,
        TABLES_DIR,
        fit_rfecv_only,
    )
    from src.data_prep import (
        ENGINEERED_RATIO_COLS,
        GENERIC_FAMILIES,
        add_engineered_features,
        apply_cutoff_filter,
        collapse_exact_xy,
        compute_inverse_duplicate_weights,
        compute_temporal_recency_weights,
        dedup_rows_with_inverse,
        load_clean_base,
        make_dedup_dataset,
        row_bytes_keys,
    )
    from src.eval_utils import (
        BOOT_SEED,
        CANONICAL_BOOT_OFFSETS,
        N_BOOT,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        get_expanding_temporal_splits,
        point_metrics,
    )

DEFAULT_TAUS: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7, 0.85)
DEFAULT_COVERAGES: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4)
DEFAULT_KS: tuple[int, ...] = (1, 3, 5)
AUT_WINDOWS: tuple[str, ...] = ("2017", "2018", "2019-2020")
FAST_OOF_SIGMOID_MODELS: frozenset[str] = frozenset(
    {"ET500_all172", "ET500_reg", "RF500_tuned", "LogReg_scaled_log1p"}
)


def _log_stage(stage: str, t0: float, msg: str = "") -> None:
    """Emit concise wall-clock stage progress."""
    elapsed = time.perf_counter() - t0
    suffix = f": {msg}" if msg else ""
    print(f"[extended {elapsed:6.1f}s] {stage}{suffix}", flush=True)


def _collapse_xy_with_summed_weights(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse identical (X, y) rows while summing sample_weight per unique pair."""
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    y_c = np.asarray(y, dtype=np.int64)
    w_c = np.asarray(sample_weight, dtype=np.float64)
    if X_c.shape[0] == 0:
        return X_c, y_c, w_c
    key_bytes = np.concatenate(
        [X_c.view(np.uint8), y_c.view(np.uint8).reshape(-1, 8)],
        axis=1,
    )
    dt = np.dtype((np.void, key_bytes.shape[1]))
    _, u_idx, u_inv = np.unique(key_bytes.view(dt).ravel(), return_index=True, return_inverse=True)
    u_inv = u_inv.ravel()
    w_sum = np.bincount(u_inv, weights=w_c, minlength=u_idx.size).astype(np.float64)
    return X_c[u_idx], y_c[u_idx], w_sum


def _select_features_fast_lazy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    seed: int,
    method: str = "mdi_et100",
    use_cache: bool = True,
    n_jobs: int = -1,
) -> np.ndarray:
    """Lazily import and run fast_models.select_features_fast."""
    try:
        from fast_models import select_features_fast
    except ImportError:  # pragma: no cover
        from src.fast_models import select_features_fast

    return select_features_fast(
        X_tr,
        y_tr,
        seed=int(seed),
        method=method,
        use_cache=use_cache,
        n_jobs=n_jobs,
    )


def remap_fold_labels(
    y_tr_fold: np.ndarray | Sequence[int],
    y_val_fold: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map fold training labels to contiguous [0..K-1] and validation labels to [0..K-1] or -1 if unseen.

    Returns (y_tr_mapped, y_val_mapped, trained_classes) where trained_classes holds the sorted
    original class IDs seen in y_tr_fold.
    """
    y_tr_arr = np.asarray(y_tr_fold, dtype=np.int64)
    trained_classes = np.unique(y_tr_arr).astype(np.int64)
    y_tr_mapped = np.searchsorted(trained_classes, y_tr_arr).astype(np.int64)

    if y_val_fold is None:
        return y_tr_mapped, np.empty(0, dtype=np.int64), trained_classes

    y_val_arr = np.asarray(y_val_fold, dtype=np.int64)
    if y_val_arr.size == 0 or trained_classes.size == 0:
        return y_tr_mapped, np.full(y_val_arr.shape, -1, dtype=np.int64), trained_classes

    idx = np.searchsorted(trained_classes, y_val_arr)
    clipped = np.minimum(idx, trained_classes.size - 1)
    in_trained = (idx < trained_classes.size) & (trained_classes[clipped] == y_val_arr)
    y_val_mapped = np.where(in_trained, idx, -1).astype(np.int64)
    return y_tr_mapped, y_val_mapped, trained_classes


def pad_proba_to_full_classes(
    probs: np.ndarray,
    trained_classes: np.ndarray | Sequence[int],
    n_classes: int,
) -> np.ndarray:
    """Scatter (n_samples, K) fold probabilities into a full (n_samples, n_classes) probability matrix."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2:
        raise ValueError(f"probs must be 2D (n_samples, K), got shape {probs_arr.shape}")
    tc = np.asarray(trained_classes, dtype=np.intp)
    n_cls = int(n_classes)
    if tc.ndim != 1 or tc.size != probs_arr.shape[1]:
        raise ValueError(
            f"trained_classes length ({tc.size}) must match probs columns ({probs_arr.shape[1]})"
        )
    if tc.size > 0 and (tc.min() < 0 or tc.max() >= n_cls):
        raise ValueError(f"trained_classes indices out of range [0, {n_cls - 1}]")

    out = np.zeros((probs_arr.shape[0], n_cls), dtype=np.float64)
    if tc.size > 0:
        out[:, tc] = probs_arr
    return out


def _probs_to_log_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"probs must be 2D (n_samples, n_classes), got shape {arr.shape}")
    return np.log(np.clip(arr, eps, 1.0))


def fit_temperature_scaling(
    probs_val: np.ndarray,
    y_val: np.ndarray | Sequence[int],
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Fit a single positive temperature T > 0 by minimizing held-out multi-class NLL."""
    log_p = _probs_to_log_probs(probs_val)
    yt = np.asarray(y_val, dtype=np.int64)
    n_samples, n_classes = log_p.shape
    if yt.shape != (n_samples,):
        raise ValueError(f"y_val shape {yt.shape} does not match probs_val rows ({n_samples},)")
    if n_samples == 0:
        return 1.0
    if yt.min() < 0 or yt.max() >= n_classes:
        raise ValueError(f"y_val indices out of range [0, {n_classes - 1}]")

    rows = np.arange(n_samples, dtype=np.intp)

    def _nll(temp: float) -> float:
        scaled = log_p / float(temp)
        lse = logsumexp(scaled, axis=1)
        return float(-np.mean(scaled[rows, yt] - lse))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    return float(res.x)


def apply_temperature_scaling(probs: np.ndarray, temp: float) -> np.ndarray:
    """Apply temperature scaling p_T = softmax(log(p) / T) to probability rows."""
    t = float(temp)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temp must be finite and > 0, got {temp}")
    log_p = _probs_to_log_probs(probs)
    if log_p.shape[0] == 0:
        return np.empty_like(log_p, dtype=np.float64)
    scaled = log_p / t
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute multi-class NLL (nats), Brier score, and ECE (in [0, 1]) over n_bins confidence bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2:
        raise ValueError(f"probs must be 2D, got shape {probs_arr.shape}")
    yt = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = probs_arr.shape
    if yt.shape != (n_samples,):
        raise ValueError(f"y_true shape {yt.shape} does not match probs rows ({n_samples},)")
    if n_samples == 0:
        nan = float("nan")
        return {"nll": nan, "brier": nan, "ece": nan}
    if yt.min() < 0 or yt.max() >= n_classes:
        raise ValueError(f"y_true indices out of range [0, {n_classes - 1}]")

    rows = np.arange(n_samples, dtype=np.intp)
    p_true = np.clip(probs_arr[rows, yt], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    brier = float(np.mean(np.sum(probs_arr * probs_arr, axis=1) - 2.0 * probs_arr[rows, yt] + 1.0))

    conf = probs_arr.max(axis=1)
    pred = probs_arr.argmax(axis=1)
    correct = (pred == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n_samples) * abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))
    return {"nll": nll, "brier": brier, "ece": float(ece)}


def _safe_nanmean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    return float(valid.mean()) if valid.size > 0 else float("nan")


def _round_or_nan(val: float, digits: int = 4) -> float:
    return round(float(val), digits) if np.isfinite(val) else float("nan")


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trap_fn = getattr(np, "trapezoid", None)
    if trap_fn is not None:
        return float(trap_fn(y, x))
    return float(np.trapz(y, x))  # pragma: no cover


def compute_risk_coverage_and_aurc(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    is_colliding_mask: np.ndarray | Sequence[bool] | None = None,
    taus: Sequence[float] = DEFAULT_TAUS,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    """Compute AURC, E-AURC, and per-threshold / per-coverage retained accuracy, Macro-F1, and subset accuracy.

    Handles 0-retained and 1-class subsets cleanly without warnings or division-by-zero errors.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2:
        raise ValueError(f"probs must be 2D, got shape {probs_arr.shape}")
    yt = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = probs_arr.shape
    if yt.shape != (n_samples,):
        raise ValueError(f"y_true shape {yt.shape} does not match probs rows ({n_samples},)")

    if is_colliding_mask is not None:
        coll_arr = np.asarray(is_colliding_mask, dtype=bool)
        if coll_arr.shape != (n_samples,):
            raise ValueError(f"is_colliding_mask shape {coll_arr.shape} != ({n_samples},)")
    else:
        coll_arr = None

    if n_samples == 0:
        nan = float("nan")
        empty_tau = [
            {
                "tau": float(tau),
                "coverage": 0.0,
                "n_retained": 0,
                "retained_acc": nan,
                "retained_mf1_present": nan,
                "colliding_acc": nan,
                "unseen_acc": nan,
                "n_colliding_retained": 0,
                "n_unseen_retained": 0,
            }
            for tau in taus
        ]
        empty_cov = [
            {
                "target_coverage": float(c),
                "tau": nan,
                "coverage": 0.0,
                "n_retained": 0,
                "retained_acc": nan,
                "retained_mf1_present": nan,
                "colliding_acc": nan,
                "unseen_acc": nan,
                "n_colliding_retained": 0,
                "n_unseen_retained": 0,
            }
            for c in coverages
        ]
        return {"aurc": nan, "e_aurc": nan, "tau_rows": empty_tau, "coverage_rows": empty_cov}

    conf = probs_arr.max(axis=1)
    y_pred = probs_arr.argmax(axis=1).astype(np.int64)
    correct = (y_pred == yt).astype(np.float64)

    # Order-invariant AURC: average correctness across exact-confidence tie groups.
    order = np.argsort(-conf, kind="mergesort")
    conf_sorted = conf[order]
    corr_sorted = correct[order]
    _, inv, counts = np.unique(conf_sorted, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=corr_sorted)
    corr_tie_avg = (sums / counts)[inv]

    cum_correct = np.cumsum(corr_tie_avg)
    ranks = np.arange(1, n_samples + 1, dtype=np.float64)
    cov_curve = ranks / float(n_samples)
    risk_curve = 1.0 - (cum_correct / ranks)
    cov_ext = np.concatenate(([0.0], cov_curve))
    risk_ext = np.concatenate(([risk_curve[0]], risk_curve))
    aurc = _trapezoid(risk_ext, cov_ext)

    err_rate = 1.0 - float(correct.mean())
    if err_rate <= 0.0:
        opt_aurc = 0.0
    elif err_rate >= 1.0:
        opt_aurc = 1.0
    else:
        opt_aurc = err_rate + (1.0 - err_rate) * float(np.log(1.0 - err_rate))
    e_aurc = float(aurc - opt_aurc)

    def _subset_metrics(mask: np.ndarray) -> dict[str, Any]:
        n_ret = int(mask.sum())
        cov = float(n_ret / n_samples)
        if n_ret == 0:
            nan = float("nan")
            return {
                "coverage": 0.0,
                "n_retained": 0,
                "retained_acc": nan,
                "retained_mf1_present": nan,
                "colliding_acc": nan,
                "unseen_acc": nan,
                "n_colliding_retained": 0,
                "n_unseen_retained": 0,
            }
        yt_sub = yt[mask]
        yp_sub = y_pred[mask]
        pres_sub = np.unique(yt_sub)
        acc_sub, _, _, mf1_sub, _ = point_metrics(yt_sub, yp_sub, n_classes, pres_sub)

        if coll_arr is not None:
            c_mask = mask & coll_arr
            u_mask = mask & (~coll_arr)
            n_c = int(c_mask.sum())
            n_u = int(u_mask.sum())
            c_acc = 100.0 * float((y_pred[c_mask] == yt[c_mask]).mean()) if n_c > 0 else float("nan")
            u_acc = 100.0 * float((y_pred[u_mask] == yt[u_mask]).mean()) if n_u > 0 else float("nan")
        else:
            n_c = 0
            n_u = 0
            c_acc = float("nan")
            u_acc = float("nan")

        return {
            "coverage": cov,
            "n_retained": n_ret,
            "retained_acc": float(acc_sub),
            "retained_mf1_present": float(mf1_sub),
            "colliding_acc": c_acc,
            "unseen_acc": u_acc,
            "n_colliding_retained": n_c,
            "n_unseen_retained": n_u,
        }

    tau_rows: list[dict[str, Any]] = []
    for tau in taus:
        t_val = float(tau)
        tau_rows.append({"tau": t_val, **_subset_metrics(conf >= t_val)})

    coverage_rows: list[dict[str, Any]] = []
    for target_cov in coverages:
        tc = float(target_cov)
        if tc >= 1.0:
            eff_tau = float(conf.min())
            mask = np.ones(n_samples, dtype=bool)
        elif tc <= 0.0:
            eff_tau = float("inf")
            mask = np.zeros(n_samples, dtype=bool)
        else:
            k = max(1, min(n_samples, int(np.ceil(tc * n_samples))))
            eff_tau = float(np.partition(conf, n_samples - k)[n_samples - k])
            mask = conf >= eff_tau
        coverage_rows.append({"target_coverage": tc, "tau": eff_tau, **_subset_metrics(mask)})

    return {
        "aurc": float(aurc),
        "e_aurc": e_aurc,
        "tau_rows": tau_rows,
        "coverage_rows": coverage_rows,
    }


def compute_train_prior_topk(
    y_train: np.ndarray | Sequence[int],
    y_true: np.ndarray | Sequence[int],
    n_classes: int | None = None,
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, float]:
    """Compute frequency-ordered training-prior Top-k accuracy (%) on y_true."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    if yt.size == 0:
        return {f"prior_top{int(k)}": float("nan") for k in ks}

    max_lbl = max(int(y_tr.max()) if y_tr.size else 0, int(yt.max())) + 1
    n_cls = int(n_classes) if n_classes is not None else max_lbl
    counts = np.bincount(y_tr, minlength=n_cls) if y_tr.size else np.zeros(n_cls, dtype=np.int64)
    ranked = np.argsort(-counts, kind="mergesort")

    out: dict[str, float] = {}
    for k in ks:
        kk = int(k)
        if kk <= 0:
            raise ValueError(f"k must be >= 1, got {k}")
        top_cls = ranked[: min(kk, n_cls)]
        out[f"prior_top{kk}"] = 100.0 * float(np.isin(yt, top_cls).mean())
    return out


def compute_topk_accuracy(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    ks: Sequence[int] = DEFAULT_KS,
    y_train: np.ndarray | Sequence[int] | None = None,
    train_prior: np.ndarray | Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute Top-k accuracy (%) from probability predictions and optional train-prior Top-k baseline."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2:
        raise ValueError(f"probs must be 2D, got shape {probs_arr.shape}")
    yt = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = probs_arr.shape
    if yt.shape != (n_samples,):
        raise ValueError(f"y_true shape {yt.shape} does not match probs rows ({n_samples},)")

    out: dict[str, float] = {}
    if n_samples == 0:
        for k in ks:
            out[f"top{int(k)}"] = float("nan")
        if y_train is not None or train_prior is not None:
            for k in ks:
                out[f"prior_top{int(k)}"] = float("nan")
        return out

    order = np.argsort(-probs_arr, axis=1, kind="mergesort")
    for k in ks:
        kk = int(k)
        if kk <= 0:
            raise ValueError(f"k must be >= 1, got {k}")
        topk_idx = order[:, : min(kk, n_classes)]
        hits = (topk_idx == yt[:, None]).any(axis=1)
        out[f"top{kk}"] = 100.0 * float(hits.mean())

    if y_train is not None:
        out.update(compute_train_prior_topk(y_train, yt, n_classes=n_classes, ks=ks))
    elif train_prior is not None:
        prior_arr = np.asarray(train_prior, dtype=np.float64)
        if prior_arr.shape != (n_classes,):
            raise ValueError(f"train_prior shape {prior_arr.shape} != ({n_classes},)")
        ranked = np.argsort(-prior_arr, kind="mergesort")
        for k in ks:
            kk = int(k)
            top_cls = ranked[: min(kk, n_classes)]
            out[f"prior_top{kk}"] = 100.0 * float(np.isin(yt, top_cls).mean())

    return out


def compute_aut(
    window_metrics: Sequence[float] | np.ndarray,
    window_counts: Sequence[int | float] | np.ndarray | None = None,
    weighting: str = "equal_span",
) -> float:
    """Compute Area Under Time (AUT) across ordered temporal windows.

    weighting='equal_span' integrates the discrete trapezoidal curve over equal intervals / (W - 1).
    weighting='sample_weighted' computes the sample-count-weighted mean across windows.
    """
    vals = np.asarray(window_metrics, dtype=np.float64)
    if vals.ndim != 1 or vals.size == 0:
        raise ValueError(f"window_metrics must be a non-empty 1D sequence, got shape {vals.shape}")
    if weighting not in ("equal_span", "sample_weighted"):
        raise ValueError(f"Unsupported weighting {weighting!r}; expected 'equal_span' or 'sample_weighted'.")

    if vals.size == 1:
        if weighting == "sample_weighted":
            if window_counts is None:
                raise ValueError("window_counts must be provided when weighting='sample_weighted'.")
            cnts = np.asarray(window_counts, dtype=np.float64)
            if cnts.shape != vals.shape or np.any(cnts < 0) or cnts.sum() <= 0:
                raise ValueError("window_counts must be non-negative with positive sum and match window_metrics.")
        return float(vals[0])

    if weighting == "equal_span":
        x = np.arange(vals.size, dtype=np.float64)
        return float(_trapezoid(vals, x) / float(vals.size - 1))

    if window_counts is None:
        raise ValueError("window_counts must be provided when weighting='sample_weighted'.")
    cnts = np.asarray(window_counts, dtype=np.float64)
    if cnts.shape != vals.shape:
        raise ValueError(f"window_counts shape {cnts.shape} != window_metrics shape {vals.shape}")
    if np.any(cnts < 0) or cnts.sum() <= 0:
        raise ValueError("window_counts must be non-negative with positive total count.")
    weights = cnts / cnts.sum()
    return float(np.dot(weights, vals))


def _fit_predict_proba_safe(
    estimator: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: dict[str, np.ndarray],
    n_classes: int,
    sample_weight: np.ndarray | None = None,
    dedup_eval: bool = False,
) -> dict[str, np.ndarray]:
    """Fit estimator on contiguous remapped training labels and pad predict_proba outputs to n_classes."""
    y_tr_map, _, trained_classes = remap_fold_labels(y_tr, None)
    est = clone(estimator)
    if sample_weight is not None:
        est.fit(X_tr, y_tr_map, sample_weight=sample_weight)
    else:
        est.fit(X_tr, y_tr_map)

    out: dict[str, np.ndarray] = {}
    for key, X_arr in X_eval.items():
        if X_arr.shape[0] == 0:
            out[key] = np.empty((0, n_classes), dtype=np.float64)
            continue
        if dedup_eval:
            X_u, inv = dedup_rows_with_inverse(X_arr)
            raw_p = est.predict_proba(X_u)[inv]
        else:
            raw_p = est.predict_proba(X_arr)
        cls_map = trained_classes[np.asarray(est.classes_, dtype=np.intp)]
        out[key] = pad_proba_to_full_classes(raw_p, cls_map, n_classes)
    return out


def _fit_logreg_scaled(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: dict[str, np.ndarray],
    n_classes: int,
    seed: int,
    dedup_eval: bool = False,
) -> dict[str, np.ndarray]:
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=int(seed)),
    )
    y_tr_map, _, trained_classes = remap_fold_labels(y_tr, None)
    pipe.fit(X_tr, y_tr_map)
    lr_step = pipe.named_steps["logisticregression"]
    cls_map = trained_classes[np.asarray(lr_step.classes_, dtype=np.intp)]
    out: dict[str, np.ndarray] = {}
    for key, X_arr in X_eval.items():
        if X_arr.shape[0] == 0:
            out[key] = np.empty((0, n_classes), dtype=np.float64)
            continue
        if dedup_eval:
            X_u, inv = dedup_rows_with_inverse(X_arr)
            raw_p = pipe.predict_proba(X_u)[inv]
        else:
            raw_p = pipe.predict_proba(X_arr)
        out[key] = pad_proba_to_full_classes(raw_p, cls_map, n_classes)
    return out


def _tune_model_on_expanding_cv(
    model_family: str,
    candidates: list[dict[str, Any]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_classes: int,
    seed: int,
    n_jobs: int,
    fast: bool = False,
) -> dict[str, Any]:
    """Select best candidate config on expanding time-ordered CV by Macro-F1 (tie-break by -NLL)."""
    best_cfg = dict(candidates[0])
    best_score = (-float("inf"), -float("inf"))

    fold_data: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]] = []
    for tr_idx, val_idx in splits:
        if len(tr_idx) == 0 or len(val_idx) == 0:
            continue
        if fast:
            X_f_u, y_f_u, w_f_u = collapse_exact_xy(X_tr[tr_idx], y_tr[tr_idx], weight_power=1.0)
            fold_data.append((X_f_u, y_f_u, w_f_u, X_tr[val_idx], y_tr[val_idx]))
        else:
            fold_data.append((X_tr[tr_idx], y_tr[tr_idx], None, X_tr[val_idx], y_tr[val_idx]))

    for cfg in candidates:
        fold_mf1: list[float] = []
        fold_nll: list[float] = []
        for X_f, y_f, w_f, X_val, y_val in fold_data:
            est = _make_estimator(model_family, cfg, seed=seed, n_jobs=n_jobs, fast=fast)
            probs_val = _fit_predict_proba_safe(
                est,
                X_f,
                y_f,
                {"val": X_val},
                n_classes,
                sample_weight=w_f,
                dedup_eval=fast,
            )["val"]
            y_pred = probs_val.argmax(axis=1)
            pres = np.unique(y_val)
            _, _, _, mf1, _ = point_metrics(y_val, y_pred, n_classes, pres)
            nll = calibration_metrics(probs_val, y_val)["nll"]
            fold_mf1.append(mf1)
            fold_nll.append(nll)
        score = (float(np.mean(fold_mf1)), -float(np.mean(fold_nll)))
        if score > best_score:
            best_score = score
            best_cfg = dict(cfg)

    return best_cfg


def _make_estimator(
    model_family: str,
    cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    fast: bool = False,
) -> Any:
    if model_family == "rf":
        return RandomForestClassifier(**cfg, random_state=int(seed), n_jobs=n_jobs)
    if model_family == "lgb":
        return lgb.LGBMClassifier(**cfg, random_state=int(seed), n_jobs=n_jobs, verbose=-1)
    if model_family == "xgb":
        use_cfg = dict(cfg)
        if fast:
            use_cfg.setdefault("max_bin", 64)
        return xgb.XGBClassifier(
            **use_cfg,
            random_state=int(seed),
            n_jobs=n_jobs,
            tree_method="hist",
            eval_metric="mlogloss",
        )
    raise ValueError(f"Unsupported model_family {model_family!r}")


def tune_temporal_hyperparams(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    years_tr: np.ndarray,
    n_classes: int,
    seed: int = 42,
    n_jobs: int = -1,
    fast: bool = False,
) -> dict[str, dict[str, Any]]:
    """Tune RF500, LightGBM, and XGBoost once on <=2016 expanding time-ordered CV."""
    splits = get_expanding_temporal_splits(years_tr)
    if all(len(tr) == 0 or len(va) == 0 for tr, va in splits):
        # Fallback for synthetic tests with arbitrary years
        n = len(y_tr)
        mid = max(1, n // 2)
        splits = [(np.arange(mid), np.arange(mid, n))]

    if fast:
        rf_grid = [
            {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": 35, "min_samples_leaf": 3, "max_features": "sqrt"},
        ]
        lgb_grid = [
            {"n_estimators": 200, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20, "colsample_bytree": 0.8},
            {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20, "colsample_bytree": 0.7},
        ]
        xgb_grid = [
            {"n_estimators": 150, "learning_rate": 0.10, "max_depth": 6, "min_child_weight": 1, "colsample_bytree": 0.8, "subsample": 0.8, "max_bin": 64},
            {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5, "colsample_bytree": 0.7, "subsample": 0.8, "max_bin": 64},
        ]
    else:
        rf_grid = [
            {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": 35, "min_samples_leaf": 3, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": 35, "min_samples_leaf": 2, "max_features": 0.25},
            {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.25},
        ]
        lgb_grid = [
            {"n_estimators": 250, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 20, "colsample_bytree": 0.8},
            {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 10, "colsample_bytree": 0.7},
            {"n_estimators": 350, "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 20, "colsample_bytree": 0.7},
            {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 30, "colsample_bytree": 0.6},
        ]
        xgb_grid = [
            {"n_estimators": 150, "learning_rate": 0.10, "max_depth": 6, "min_child_weight": 1, "colsample_bytree": 0.8, "subsample": 0.8},
            {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 3, "colsample_bytree": 0.7, "subsample": 0.8},
            {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5, "colsample_bytree": 0.7, "subsample": 0.8},
            {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 8, "min_child_weight": 2, "colsample_bytree": 0.6, "subsample": 0.9},
        ]

    return {
        "RF500_tuned": _tune_model_on_expanding_cv("rf", rf_grid, X_tr, y_tr, splits, n_classes, seed, n_jobs, fast=fast),
        "LightGBM_tuned": _tune_model_on_expanding_cv("lgb", lgb_grid, X_tr, y_tr, splits, n_classes, seed, n_jobs, fast=fast),
        "XGBoost_tuned": _tune_model_on_expanding_cv("xgb", xgb_grid, X_tr, y_tr, splits, n_classes, seed, n_jobs, fast=fast),
    }


def _tuning_cache_key(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    years_tr: np.ndarray,
    n_classes: int,
    seed: int,
    fast: bool,
) -> str:
    X_arr = np.ascontiguousarray(X_tr)
    y_arr = np.ascontiguousarray(y_tr)
    yr_arr = np.ascontiguousarray(years_tr)
    payload = {
        "x_sha256": hashlib.sha256(X_arr).hexdigest(),
        "x_shape": list(X_arr.shape),
        "x_dtype": str(X_arr.dtype),
        "y_sha256": hashlib.sha256(y_arr).hexdigest(),
        "y_shape": list(y_arr.shape),
        "y_dtype": str(y_arr.dtype),
        "years_sha256": hashlib.sha256(yr_arr).hexdigest(),
        "years_shape": list(yr_arr.shape),
        "years_dtype": str(yr_arr.dtype),
        "n_classes": int(n_classes),
        "seed": int(seed),
        "fast": bool(fast),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def load_or_tune_temporal_hyperparams(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    years_tr: np.ndarray,
    n_classes: int,
    seed: int = 42,
    n_jobs: int = -1,
    use_cache: bool = True,
    fast: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load persistently cached tuned hyperparameters or run tune_temporal_hyperparams once."""
    resolved_cache_dir = Path(cache_dir) if cache_dir is not None else (RESULTS_DIR / "cache")
    key = _tuning_cache_key(X_tr, y_tr, years_tr, n_classes=n_classes, seed=seed, fast=fast)
    cache_path = resolved_cache_dir / f"tuned_params_{key}.json"

    if use_cache and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    tuned = tune_temporal_hyperparams(
        X_tr,
        y_tr,
        years_tr,
        n_classes=n_classes,
        seed=seed,
        n_jobs=n_jobs,
        fast=fast,
    )

    if use_cache:
        resolved_cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(tuned, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, cache_path)

    return tuned


def _fit_time_ordered_rfecv_safe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    estimator_cfg: dict[str, Any],
    scoring: str,
    step: int,
    use_cache: bool,
    deterministic: bool,
) -> Any:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        return fit_rfecv_only(
            X_tr,
            y_tr,
            seed=seed,
            step=step,
            cv=cv_splits,
            estimator_cfg=estimator_cfg,
            scoring=scoring,
            use_cache=use_cache,
            deterministic=deterministic,
        )


def _calibrate_oof_sigmoid_cv3(
    estimator: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: dict[str, np.ndarray],
    n_classes: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Fit 3-fold stratified OOF sigmoid calibration on training data, safe for missing/rare classes."""
    y_tr_map, _, trained_classes = remap_fold_labels(y_tr, None)
    counts = np.bincount(y_tr_map)
    min_cnt = int(counts.min()) if counts.size else 0
    if min_cnt >= 3:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    elif min_cnt >= 2:
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(seed))
    else:
        return _fit_predict_proba_safe(estimator, X_tr, y_tr, X_eval, n_classes)

    cal = CalibratedClassifierCV(estimator=clone(estimator), cv=cv, method="sigmoid")
    cal.fit(X_tr, y_tr_map)
    cls_map = trained_classes[np.asarray(cal.classes_, dtype=np.intp)]
    return {
        k: pad_proba_to_full_classes(cal.predict_proba(X_arr), cls_map, n_classes)
        for k, X_arr in X_eval.items()
    }


def _evaluate_predictions_across_windows(
    regime: str,
    windows: list[tuple[str, np.ndarray]],
    y_all_te: np.ndarray,
    dates_all_te: np.ndarray,
    preds_by_model_seed: dict[str, list[np.ndarray]],
    n_classes: int,
    boot_offset_base: int,
    n_features_by_model: dict[str, int] | None = None,
    per_window_offsets: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[np.ndarray]]]]:
    """Aggregate point metrics and paired date-cluster bootstrap CIs across windows.

    Returns (summary_rows, boot_draws_by_window) where boot_draws_by_window[wn][model] is a list of (B, 4) arrays.
    """
    rows: list[dict[str, Any]] = []
    boot_draws_by_window: dict[str, dict[str, list[np.ndarray]]] = {}

    for wn, mask in windows:
        yw = y_all_te[mask]
        if yw.size == 0:
            continue
        pres = np.unique(yw).astype(np.int64)
        dw = dates_all_te[mask]
        offset = CANONICAL_BOOT_OFFSETS.get(wn, boot_offset_base) if per_window_offsets else boot_offset_base
        if not per_window_offsets:
            offset = boot_offset_base + sum(ord(c) for c in wn) % 97
        bw, n_dates = build_date_cluster_boot_weights(dw, BOOT_SEED + offset)

        boot_draws_by_window[wn] = {m: [] for m in preds_by_model_seed}
        pts_by_model: dict[str, list[tuple[float, float, float, float, float]]] = {
            m: [] for m in preds_by_model_seed
        }
        n_seeds = len(next(iter(preds_by_model_seed.values())))
        for s_i in range(n_seeds):
            preds_s = {m: preds_by_model_seed[m][s_i][mask] for m in preds_by_model_seed}
            for m, yp_m in preds_s.items():
                pts_by_model[m].append(point_metrics(yw, yp_m, n_classes, pres))
            b_res, _, _ = bootstrap_from_weights(yw, preds_s, n_classes, pres, bw)
            for m in preds_by_model_seed:
                boot_draws_by_window[wn][m].append(b_res[m])

        for m in preds_by_model_seed:
            agg = aggregate_seed_and_boot_metrics(pts_by_model[m], boot_draws_by_window[wn][m], round_digits=4)
            rows.append(
                {
                    "regime": regime,
                    "window": wn,
                    "model": m,
                    "n_rows": int(yw.size),
                    "n_present_fams": int(pres.size),
                    "n_unique_dates": int(n_dates),
                    "n_features": int(n_features_by_model[m]) if n_features_by_model and m in n_features_by_model else -1,
                    **agg,
                }
            )
    return rows, boot_draws_by_window


def _evaluate_random_regime(
    regime: str,
    window_label: str,
    df_src: pd.DataFrame,
    base_feature_cols: list[str],
    eng_feature_cols: list[str],
    log1p_feature_cols: list[str],
    fam_to_idx: dict[str, int],
    n_classes: int,
    tuned_cfgs: dict[str, dict[str, Any]],
    seeds: Sequence[int],
    boot_offset: int,
    use_cache: bool,
    deterministic: bool,
    n_jobs: int,
    fast: bool = False,
) -> list[dict[str, Any]]:
    X_base = df_src[base_feature_cols].to_numpy(dtype=np.float32)
    X_eng = df_src[eng_feature_cols].to_numpy(dtype=np.float32)
    X_log1p = df_src[log1p_feature_cols].to_numpy(dtype=np.float32)
    y_all = np.array([fam_to_idx[f] for f in df_src["MalFamily"]], dtype=np.int64)
    dates_all = df_src["_h_str"].to_numpy()
    all_labels = np.arange(n_classes, dtype=np.int64)

    date_mult, date_inv, _ = build_shared_date_cluster_mult(dates_all, BOOT_SEED + boot_offset)

    model_names = [
        "ET500_all172",
        "ET500_rfecv",
        "ET500_reg",
        "RF500_tuned",
        "LightGBM_tuned",
        "XGBoost_tuned",
        "LogReg_scaled_log1p",
        "ET500_eng177",
        "ET500_invdup_vec_p10",
    ]
    n_feat_map = {
        "ET500_all172": len(base_feature_cols),
        "ET500_reg": len(base_feature_cols),
        "RF500_tuned": len(base_feature_cols),
        "LightGBM_tuned": len(base_feature_cols),
        "XGBoost_tuned": len(base_feature_cols),
        "LogReg_scaled_log1p": len(log1p_feature_cols),
        "ET500_eng177": len(eng_feature_cols),
        "ET500_invdup_vec_p10": len(base_feature_cols),
    }
    pts_by_model: dict[str, list[tuple[float, float, float, float, float]]] = {m: [] for m in model_names}
    boot_by_model: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    n_dates_list: list[int] = []
    rfecv_feats: list[int] = []
    n_te_last = 0

    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=int(seed))
        tr_idx, te_idx = next(sss.split(X_base, y_all))
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]
        n_te_last = len(y_te)
        n_dates_list.append(int(pd.Series(dates_all[te_idx]).nunique()))

        if fast:
            sel = _select_features_fast_lazy(
                X_base[tr_idx],
                y_tr,
                seed=int(seed),
                method="mdi_et100",
                use_cache=use_cache,
                n_jobs=n_jobs,
            )
            X_b_tr, y_b_tr, w_b_tr = collapse_exact_xy(X_base[tr_idx], y_tr, weight_power=1.0)
            X_e_tr, y_e_tr, w_e_tr = collapse_exact_xy(X_eng[tr_idx], y_tr, weight_power=1.0)
            w_vec_raw = compute_inverse_duplicate_weights(X_base[tr_idx], mode="vec", power=1.0)
            X_v_tr, y_v_tr, w_v_tr = _collapse_xy_with_summed_weights(X_base[tr_idx], y_tr, w_vec_raw)
        else:
            rfecv = fit_rfecv_only(
                X_base[tr_idx],
                y_tr,
                seed=int(seed),
                use_cache=use_cache,
                deterministic=deterministic,
            )
            sel = rfecv.support_
            X_b_tr, y_b_tr, w_b_tr = X_base[tr_idx], y_tr, None
            X_e_tr, y_e_tr, w_e_tr = X_eng[tr_idx], y_tr, None
            X_v_tr, y_v_tr = X_base[tr_idx], y_tr
            w_v_tr = compute_inverse_duplicate_weights(X_base[tr_idx], mode="vec", power=1.0)
        rfecv_feats.append(int(sel.sum()))

        preds_s: dict[str, np.ndarray] = {}
        preds_s["ET500_all172"] = _fit_predict_proba_safe(
            ExtraTreesClassifier(n_estimators=500, random_state=int(seed), n_jobs=n_jobs),
            X_b_tr,
            y_b_tr,
            {"te": X_base[te_idx]},
            n_classes,
            sample_weight=w_b_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["ET500_rfecv"] = _fit_predict_proba_safe(
            ExtraTreesClassifier(n_estimators=500, random_state=int(seed), n_jobs=n_jobs),
            X_b_tr[:, sel],
            y_b_tr,
            {"te": X_base[te_idx][:, sel]},
            n_classes,
            sample_weight=w_b_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["ET500_reg"] = _fit_predict_proba_safe(
            ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_depth=35, random_state=int(seed), n_jobs=n_jobs),
            X_b_tr,
            y_b_tr,
            {"te": X_base[te_idx]},
            n_classes,
            sample_weight=w_b_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["RF500_tuned"] = _fit_predict_proba_safe(
            _make_estimator("rf", tuned_cfgs["RF500_tuned"], seed=int(seed), n_jobs=n_jobs, fast=fast),
            X_b_tr,
            y_b_tr,
            {"te": X_base[te_idx]},
            n_classes,
            sample_weight=w_b_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["LightGBM_tuned"] = _fit_predict_proba_safe(
            _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=int(seed), n_jobs=n_jobs, fast=fast),
            X_b_tr,
            y_b_tr,
            {"te": X_base[te_idx]},
            n_classes,
            sample_weight=w_b_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["XGBoost_tuned"] = _fit_predict_proba_safe(
            _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=int(seed), n_jobs=n_jobs, fast=fast),
            X_b_tr,
            y_b_tr,
            {"te": X_base[te_idx]},
            n_classes,
            sample_weight=w_b_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["LogReg_scaled_log1p"] = _fit_logreg_scaled(
            X_log1p[tr_idx],
            y_tr,
            {"te": X_log1p[te_idx]},
            n_classes,
            seed=int(seed),
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["ET500_eng177"] = _fit_predict_proba_safe(
            ExtraTreesClassifier(n_estimators=500, random_state=int(seed), n_jobs=n_jobs),
            X_e_tr,
            y_e_tr,
            {"te": X_eng[te_idx]},
            n_classes,
            sample_weight=w_e_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)
        preds_s["ET500_invdup_vec_p10"] = _fit_predict_proba_safe(
            ExtraTreesClassifier(n_estimators=500, random_state=int(seed), n_jobs=n_jobs),
            X_v_tr,
            y_v_tr,
            {"te": X_base[te_idx]},
            n_classes,
            sample_weight=w_v_tr,
            dedup_eval=fast,
        )["te"].argmax(axis=1)

        bw = date_mult[:, date_inv[te_idx]]
        b_res, _, _ = bootstrap_from_weights(y_te, preds_s, n_classes, all_labels, bw)
        for m in model_names:
            pts_by_model[m].append(point_metrics(y_te, preds_s[m], n_classes, all_labels))
            boot_by_model[m].append(b_res[m])

    n_feat_map["ET500_rfecv"] = int(round(float(np.mean(rfecv_feats))))
    nd_avg = int(round(float(np.mean(n_dates_list))))
    out: list[dict[str, Any]] = []
    for m in model_names:
        agg = aggregate_seed_and_boot_metrics(pts_by_model[m], boot_by_model[m], round_digits=4)
        out.append(
            {
                "regime": regime,
                "window": window_label,
                "model": m,
                "n_rows": int(n_te_last),
                "n_present_fams": int(n_classes),
                "n_unique_dates": nd_avg,
                "n_features": int(n_feat_map[m]),
                **agg,
            }
        )
    return out


def _build_temporal_masks(te_df: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    return [
        ("2017", (te_df["_h_window"] == "2017").to_numpy()),
        ("2018", (te_df["_h_window"] == "2018").to_numpy()),
        ("2019-2020", (te_df["_h_window"] == "2019-2020").to_numpy()),
        ("POOLED_2017_2020", np.ones(len(te_df), dtype=bool)),
        ("POOLED_2017_2020_excl_SMSreg", (te_df["MalFamily"] != "SMSreg").to_numpy()),
        ("POOLED_2017_2020_excl_6_15_2018", (te_df["_h_str"] != "6/15/2018").to_numpy()),
    ]


def run_extended_benchmark_on_frame(
    df_shared: pd.DataFrame,
    base_feature_cols: list[str],
    kept_fams: list[str],
    *,
    use_cache: bool = True,
    deterministic: bool = False,
    seeds: Sequence[int] | None = None,
    n_jobs: int = -1,
    rfecv_step: int = 10,
    write_outputs: bool = True,
    tables_dir: Path = TABLES_DIR,
    fast: bool = False,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full extended benchmark on a pre-filtered KronoDroid-shaped DataFrame."""
    t0 = time.perf_counter()
    seed_list = list(SEEDS) if seeds is None else [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed.")
    resolved_cache_dir = Path(cache_dir) if cache_dir is not None else (Path(tables_dir).parent / "cache")

    df_work, log1p_feature_cols = add_engineered_features(df_shared, base_feature_cols, include_log1p=True)
    eng_feature_cols = list(base_feature_cols) + list(ENGINEERED_RATIO_COLS)

    n_classes = len(kept_fams)
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    df_work = df_work.copy()
    df_work["_y"] = [fam_to_idx[f] for f in df_work["MalFamily"]]

    tr_df = df_work[df_work["_h_year"] <= CUTOFF_YEAR].copy()
    te_df = df_work[df_work["_h_year"] > CUTOFF_YEAR].copy()
    if tr_df.empty or te_df.empty:
        raise ValueError("Both <=2016 train and >2016 test rows must be non-empty.")

    X_tr_base = tr_df[base_feature_cols].to_numpy(dtype=np.float32)
    X_tr_eng = tr_df[eng_feature_cols].to_numpy(dtype=np.float32)
    X_tr_log1p = tr_df[log1p_feature_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["_y"].to_numpy(dtype=np.int64)
    years_tr = tr_df["_h_year"].to_numpy(dtype=np.int64)

    X_te_base = te_df[base_feature_cols].to_numpy(dtype=np.float32)
    X_te_eng = te_df[eng_feature_cols].to_numpy(dtype=np.float32)
    X_te_log1p = te_df[log1p_feature_cols].to_numpy(dtype=np.float32)
    y_te = te_df["_y"].to_numpy(dtype=np.int64)
    dates_te = te_df["_h_str"].to_numpy()

    # 1. Tune RF500, LightGBM, XGBoost ONCE on <=2016 expanding CV with seed=42 (or first seed)
    tune_seed = 42 if 42 in seed_list else seed_list[0]
    _log_stage("tuning", t0, f"seed={tune_seed}, fast={fast}, use_cache={use_cache}")
    tuned_cfgs = load_or_tune_temporal_hyperparams(
        X_tr_base,
        y_tr,
        years_tr,
        n_classes=n_classes,
        seed=tune_seed,
        n_jobs=n_jobs,
        use_cache=use_cache,
        fast=fast,
        cache_dir=resolved_cache_dir,
    )
    _log_stage("tuning_done", t0)

    # Precompute sample weights on base 172 features (all normalized to mean == 1.0)
    w_vec_p05 = compute_inverse_duplicate_weights(X_tr_base, mode="vec", power=0.5)
    w_vec_p10 = compute_inverse_duplicate_weights(X_tr_base, mode="vec", power=1.0)
    w_vl_p05 = compute_inverse_duplicate_weights(X_tr_base, y=y_tr, mode="vec_label", power=0.5)
    w_vl_p10 = compute_inverse_duplicate_weights(X_tr_base, y=y_tr, mode="vec_label", power=1.0)
    w_recency = compute_temporal_recency_weights(years_tr, cutoff_year=CUTOFF_YEAR, half_life=2.0, min_weight=0.10)

    if fast:
        X_tr_b_u, y_tr_b_u, w_tr_b_u = collapse_exact_xy(X_tr_base, y_tr, weight_power=1.0)
        X_tr_e_u, y_tr_e_u, w_tr_e_u = collapse_exact_xy(X_tr_eng, y_tr, weight_power=1.0)
        X_tr_vp05_u, y_tr_vp05_u, w_tr_vp05_u = _collapse_xy_with_summed_weights(X_tr_base, y_tr, w_vec_p05)
        X_tr_vp10_u, y_tr_vp10_u, w_tr_vp10_u = _collapse_xy_with_summed_weights(X_tr_base, y_tr, w_vec_p10)
        X_tr_vl05_u, y_tr_vl05_u, w_tr_vl05_u = collapse_exact_xy(
            X_tr_base, y_tr, weight_power=0.5, normalize_weights=True
        )
        X_tr_vl10_u, y_tr_vl10_u, w_tr_vl10_u = collapse_exact_xy(
            X_tr_base, y_tr, weight_power=0.0, normalize_weights=True
        )
        X_tr_rec_u, y_tr_rec_u, w_tr_rec_u = _collapse_xy_with_summed_weights(X_tr_base, y_tr, w_recency)

    # Precompute calibration split (<=2015 -> 2016) with fallback for tiny synthetic fixtures
    le2015_mask = years_tr <= (CUTOFF_YEAR - 1)
    y2016_mask = years_tr == CUTOFF_YEAR
    if not le2015_mask.any() or not y2016_mask.any():
        sss_cal = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=tune_seed)
        cal_tr_idx, cal_val_idx = next(sss_cal.split(X_tr_base, y_tr))
    else:
        cal_tr_idx = np.flatnonzero(le2015_mask)
        cal_val_idx = np.flatnonzero(y2016_mask)

    expanding_splits = get_expanding_temporal_splits(years_tr)
    has_valid_exp = all(len(tr) > 0 and len(va) > 0 for tr, va in expanding_splits)
    if not has_valid_exp:
        n_t = len(y_tr)
        expanding_splits = [(np.arange(max(1, n_t // 2)), np.arange(max(1, n_t // 2), n_t))]

    # Seen/colliding vs unseen-vector mask on base 172 features
    tr_keys_set = set(row_bytes_keys(X_tr_base))
    te_keys = row_bytes_keys(X_te_base)
    is_colliding_te = np.array([k in tr_keys_set for k in te_keys], dtype=bool)

    temporal_model_names = [
        "ET500_all172",
        "ET500_rfecv",
        "ET500_reg",
        "RF500_tuned",
        "LightGBM_tuned",
        "XGBoost_tuned",
        "LogReg_scaled_log1p",
        "ET500_eng177",
        "ET500_reg_eng177",
        "LightGBM_tuned_eng177",
        "XGBoost_tuned_eng177",
        "ET500_to_rfecv_acc_et200",
        "ET500_to_rfecv_f1_et200",
        "ET500_to_rfecv_bacc_et200",
        "ET500_to_rfecv_acc_rf100",
        "ET500_to_rfecv_f1_rf100",
        "ET500_invdup_vec_p05",
        "ET500_invdup_vec_p10",
        "ET500_invdup_veclbl_p05",
        "ET500_invdup_veclbl_p10",
        "ET500_recency",
        "LightGBM_invdup_vec_p10",
        "LightGBM_invdup_veclbl_p10",
        "LightGBM_recency",
        "XGBoost_invdup_vec_p10",
        "XGBoost_invdup_veclbl_p10",
        "XGBoost_recency",
    ]
    preds_temp: dict[str, list[np.ndarray]] = {m: [] for m in temporal_model_names}
    probs_temp: dict[str, list[np.ndarray]] = {m: [] for m in temporal_model_names}

    cal_models = [
        "ET500_all172",
        "ET500_reg",
        "RF500_tuned",
        "LightGBM_tuned",
        "XGBoost_tuned",
        "LogReg_scaled_log1p",
    ]
    probs_cal_ts2016: dict[str, list[np.ndarray]] = {m: [] for m in cal_models}
    probs_cal_oof3: dict[str, list[np.ndarray]] = {m: [] for m in cal_models}
    temps_2016: dict[str, list[float]] = {m: [] for m in cal_models}
    rfecv_counts: dict[str, list[int]] = {
        "ET500_rfecv": [],
        "ET500_to_rfecv_acc_et200": [],
        "ET500_to_rfecv_f1_et200": [],
        "ET500_to_rfecv_bacc_et200": [],
        "ET500_to_rfecv_acc_rf100": [],
        "ET500_to_rfecv_f1_rf100": [],
    }

    _log_stage("temporal", t0, f"seeds={seed_list}, fast={fast}")
    for seed in seed_list:
        to_specs = [
            ("ET500_to_rfecv_acc_et200", {"type": "et", "n_estimators": 200}, "accuracy"),
            ("ET500_to_rfecv_f1_et200", {"type": "et", "n_estimators": 200}, "f1_macro"),
            ("ET500_to_rfecv_bacc_et200", {"type": "et", "n_estimators": 200}, "balanced_accuracy"),
            ("ET500_to_rfecv_acc_rf100", {"type": "rf", "n_estimators": 100}, "accuracy"),
            ("ET500_to_rfecv_f1_rf100", {"type": "rf", "n_estimators": 100}, "f1_macro"),
        ]
        to_masks: dict[str, np.ndarray] = {}

        if fast:
            # One cached MDI ET100 selector replaces the 6 redundant RFECV runs per seed.
            sel_rand = _select_features_fast_lazy(
                X_tr_base,
                y_tr,
                seed=seed,
                method="mdi_et100",
                use_cache=use_cache,
                n_jobs=n_jobs,
            )
            rfecv_counts["ET500_rfecv"].append(int(sel_rand.sum()))
            for mname, _, _ in to_specs:
                to_masks[mname] = sel_rand
                rfecv_counts[mname].append(int(sel_rand.sum()))
        else:
            # Baseline random-CV RFECV (shared cache with benchmark.py)
            rfecv_rand = fit_rfecv_only(
                X_tr_base,
                y_tr,
                seed=seed,
                use_cache=use_cache,
                deterministic=deterministic,
            )
            sel_rand = rfecv_rand.support_
            rfecv_counts["ET500_rfecv"].append(int(sel_rand.sum()))

            # Time-ordered expanding RFECVs
            for mname, ecfg, sc in to_specs:
                cfg_use = dict(ecfg)
                if not deterministic and n_jobs != -1:
                    cfg_use["n_jobs"] = n_jobs
                r_to = _fit_time_ordered_rfecv_safe(
                    X_tr_base,
                    y_tr,
                    seed=seed,
                    cv_splits=expanding_splits,
                    estimator_cfg=cfg_use,
                    scoring=sc,
                    step=rfecv_step,
                    use_cache=use_cache,
                    deterministic=deterministic,
                )
                to_masks[mname] = r_to.support_
                rfecv_counts[mname].append(int(r_to.support_.sum()))

        # Core models + calibration models: (name, est, X_fit, y_fit, X_pred_te, sw, X_raw_cal)
        if fast:
            core_specs: list[tuple[str, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]] = [
                ("ET500_all172", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_b_u, y_tr_b_u, X_te_base, w_tr_b_u, X_tr_base),
                ("ET500_rfecv", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_b_u[:, sel_rand], y_tr_b_u, X_te_base[:, sel_rand], w_tr_b_u, X_tr_base[:, sel_rand]),
                ("ET500_reg", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_depth=35, random_state=seed, n_jobs=n_jobs), X_tr_b_u, y_tr_b_u, X_te_base, w_tr_b_u, X_tr_base),
                ("RF500_tuned", _make_estimator("rf", tuned_cfgs["RF500_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_b_u, y_tr_b_u, X_te_base, w_tr_b_u, X_tr_base),
                ("LightGBM_tuned", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_b_u, y_tr_b_u, X_te_base, w_tr_b_u, X_tr_base),
                ("XGBoost_tuned", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_b_u, y_tr_b_u, X_te_base, w_tr_b_u, X_tr_base),
                ("ET500_eng177", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_e_u, y_tr_e_u, X_te_eng, w_tr_e_u, X_tr_eng),
                ("ET500_reg_eng177", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_depth=35, random_state=seed, n_jobs=n_jobs), X_tr_e_u, y_tr_e_u, X_te_eng, w_tr_e_u, X_tr_eng),
                ("LightGBM_tuned_eng177", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_e_u, y_tr_e_u, X_te_eng, w_tr_e_u, X_tr_eng),
                ("XGBoost_tuned_eng177", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_e_u, y_tr_e_u, X_te_eng, w_tr_e_u, X_tr_eng),
                ("ET500_invdup_vec_p05", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_vp05_u, y_tr_vp05_u, X_te_base, w_tr_vp05_u, X_tr_base),
                ("ET500_invdup_vec_p10", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_vp10_u, y_tr_vp10_u, X_te_base, w_tr_vp10_u, X_tr_base),
                ("ET500_invdup_veclbl_p05", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_vl05_u, y_tr_vl05_u, X_te_base, w_tr_vl05_u, X_tr_base),
                ("ET500_invdup_veclbl_p10", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_vl10_u, y_tr_vl10_u, X_te_base, w_tr_vl10_u, X_tr_base),
                ("ET500_recency", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_rec_u, y_tr_rec_u, X_te_base, w_tr_rec_u, X_tr_base),
                ("LightGBM_invdup_vec_p10", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_vp10_u, y_tr_vp10_u, X_te_base, w_tr_vp10_u, X_tr_base),
                ("LightGBM_invdup_veclbl_p10", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_vl10_u, y_tr_vl10_u, X_te_base, w_tr_vl10_u, X_tr_base),
                ("LightGBM_recency", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_rec_u, y_tr_rec_u, X_te_base, w_tr_rec_u, X_tr_base),
                ("XGBoost_invdup_vec_p10", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_vp10_u, y_tr_vp10_u, X_te_base, w_tr_vp10_u, X_tr_base),
                ("XGBoost_invdup_veclbl_p10", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_vl10_u, y_tr_vl10_u, X_te_base, w_tr_vl10_u, X_tr_base),
                ("XGBoost_recency", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs, fast=True), X_tr_rec_u, y_tr_rec_u, X_te_base, w_tr_rec_u, X_tr_base),
            ]
            for mname, _, _ in to_specs:
                sel_m = to_masks[mname]
                core_specs.append(
                    (mname, ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_b_u[:, sel_m], y_tr_b_u, X_te_base[:, sel_m], w_tr_b_u, X_tr_base[:, sel_m])
                )
        else:
            core_specs = [
                ("ET500_all172", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, None, X_tr_base),
                ("ET500_rfecv", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base[:, sel_rand], y_tr, X_te_base[:, sel_rand], None, X_tr_base[:, sel_rand]),
                ("ET500_reg", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_depth=35, random_state=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, None, X_tr_base),
                ("RF500_tuned", _make_estimator("rf", tuned_cfgs["RF500_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, None, X_tr_base),
                ("LightGBM_tuned", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, None, X_tr_base),
                ("XGBoost_tuned", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, None, X_tr_base),
                ("ET500_eng177", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_eng, y_tr, X_te_eng, None, X_tr_eng),
                ("ET500_reg_eng177", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_depth=35, random_state=seed, n_jobs=n_jobs), X_tr_eng, y_tr, X_te_eng, None, X_tr_eng),
                ("LightGBM_tuned_eng177", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs), X_tr_eng, y_tr, X_te_eng, None, X_tr_eng),
                ("XGBoost_tuned_eng177", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs), X_tr_eng, y_tr, X_te_eng, None, X_tr_eng),
                ("ET500_invdup_vec_p05", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vec_p05, X_tr_base),
                ("ET500_invdup_vec_p10", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vec_p10, X_tr_base),
                ("ET500_invdup_veclbl_p05", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vl_p05, X_tr_base),
                ("ET500_invdup_veclbl_p10", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vl_p10, X_tr_base),
                ("ET500_recency", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_recency, X_tr_base),
                ("LightGBM_invdup_vec_p10", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vec_p10, X_tr_base),
                ("LightGBM_invdup_veclbl_p10", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vl_p10, X_tr_base),
                ("LightGBM_recency", _make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_recency, X_tr_base),
                ("XGBoost_invdup_vec_p10", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vec_p10, X_tr_base),
                ("XGBoost_invdup_veclbl_p10", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_vl_p10, X_tr_base),
                ("XGBoost_recency", _make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs), X_tr_base, y_tr, X_te_base, w_recency, X_tr_base),
            ]
            for mname, _, _ in to_specs:
                sel_m = to_masks[mname]
                core_specs.append(
                    (mname, ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_tr_base[:, sel_m], y_tr, X_te_base[:, sel_m], None, X_tr_base[:, sel_m])
                )

        for mname, est, X_fit, y_fit, X_pred_te, sw, X_raw_cal in core_specs:
            p_te = _fit_predict_proba_safe(
                est, X_fit, y_fit, {"te": X_pred_te}, n_classes, sample_weight=sw, dedup_eval=fast
            )["te"]
            probs_temp[mname].append(p_te)
            preds_temp[mname].append(p_te.argmax(axis=1))

            if mname in cal_models:
                if fast:
                    X_cal_u, y_cal_u, w_cal_u = collapse_exact_xy(X_raw_cal[cal_tr_idx], y_tr[cal_tr_idx], weight_power=1.0)
                    p_2016 = _fit_predict_proba_safe(
                        est, X_cal_u, y_cal_u, {"val": X_raw_cal[cal_val_idx]}, n_classes, sample_weight=w_cal_u, dedup_eval=True
                    )["val"]
                else:
                    p_2016 = _fit_predict_proba_safe(
                        est, X_raw_cal[cal_tr_idx], y_tr[cal_tr_idx], {"val": X_raw_cal[cal_val_idx]}, n_classes
                    )["val"]
                t_opt = fit_temperature_scaling(p_2016, y_tr[cal_val_idx])
                temps_2016[mname].append(t_opt)
                probs_cal_ts2016[mname].append(apply_temperature_scaling(p_te, t_opt))
                if (not fast) or (mname in FAST_OOF_SIGMOID_MODELS):
                    probs_cal_oof3[mname].append(
                        _calibrate_oof_sigmoid_cv3(est, X_raw_cal, y_tr, {"te": X_pred_te}, n_classes, seed=seed)["te"]
                    )

        # LogReg_scaled_log1p
        p_lr = _fit_logreg_scaled(X_tr_log1p, y_tr, {"te": X_te_log1p}, n_classes, seed=seed, dedup_eval=fast)["te"]
        probs_temp["LogReg_scaled_log1p"].append(p_lr)
        preds_temp["LogReg_scaled_log1p"].append(p_lr.argmax(axis=1))

        p_lr_2016 = _fit_logreg_scaled(
            X_tr_log1p[cal_tr_idx], y_tr[cal_tr_idx], {"val": X_tr_log1p[cal_val_idx]}, n_classes, seed=seed, dedup_eval=fast
        )["val"]
        t_lr = fit_temperature_scaling(p_lr_2016, y_tr[cal_val_idx])
        temps_2016["LogReg_scaled_log1p"].append(t_lr)
        probs_cal_ts2016["LogReg_scaled_log1p"].append(apply_temperature_scaling(p_lr, t_lr))
        lr_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        probs_cal_oof3["LogReg_scaled_log1p"].append(
            _calibrate_oof_sigmoid_cv3(lr_pipe, X_tr_log1p, y_tr, {"te": X_te_log1p}, n_classes, seed=seed)["te"]
        )

    n_feat_temporal: dict[str, int] = {m: len(base_feature_cols) for m in temporal_model_names}
    n_feat_temporal["LogReg_scaled_log1p"] = len(log1p_feature_cols)
    for m_eng in ("ET500_eng177", "ET500_reg_eng177", "LightGBM_tuned_eng177", "XGBoost_tuned_eng177"):
        n_feat_temporal[m_eng] = len(eng_feature_cols)
    for m_rf, cnts in rfecv_counts.items():
        n_feat_temporal[m_rf] = int(round(float(np.mean(cnts))))

    temporal_windows = _build_temporal_masks(te_df)
    metrics_rows, _ = _evaluate_predictions_across_windows(
        "temporal_le2016",
        temporal_windows,
        y_te,
        dates_te,
        preds_temp,
        n_classes,
        CANONICAL_BOOT_OFFSETS["temporal_le2016"],
        n_features_by_model=n_feat_temporal,
        per_window_offsets=True,
    )

    # 2. Random 70/30
    _log_stage("random", t0, f"seeds={seed_list}, fast={fast}")
    metrics_rows.extend(
        _evaluate_random_regime(
            "random_70_30",
            "all_67_families",
            df_work,
            base_feature_cols,
            eng_feature_cols,
            log1p_feature_cols,
            fam_to_idx,
            n_classes,
            tuned_cfgs,
            seed_list,
            CANONICAL_BOOT_OFFSETS["random_70_30"],
            use_cache=use_cache,
            deterministic=deterministic,
            n_jobs=n_jobs,
            fast=fast,
        )
    )

    # 3. Dedup Temporal <=2016
    _log_stage("dedup_temporal", t0, f"seeds={seed_list}, fast={fast}")
    df_dedup, kept_fams_d, _ = make_dedup_dataset(df_work, base_feature_cols, CUTOFF_YEAR)
    n_classes_d = len(kept_fams_d)
    f2i_d = {f: i for i, f in enumerate(kept_fams_d)}
    df_dedup = df_dedup.copy()
    df_dedup["_y"] = [f2i_d[f] for f in df_dedup["MalFamily"]]
    tr_dd = df_dedup[df_dedup["_h_year"] <= CUTOFF_YEAR]
    te_dd = df_dedup[df_dedup["_h_year"] > CUTOFF_YEAR]
    if not tr_dd.empty and not te_dd.empty:
        X_tr_dd_b = tr_dd[base_feature_cols].to_numpy(dtype=np.float32)
        X_te_dd_b = te_dd[base_feature_cols].to_numpy(dtype=np.float32)
        X_tr_dd_e = tr_dd[eng_feature_cols].to_numpy(dtype=np.float32)
        X_te_dd_e = te_dd[eng_feature_cols].to_numpy(dtype=np.float32)
        X_tr_dd_l = tr_dd[log1p_feature_cols].to_numpy(dtype=np.float32)
        X_te_dd_l = te_dd[log1p_feature_cols].to_numpy(dtype=np.float32)
        y_tr_dd = tr_dd["_y"].to_numpy(dtype=np.int64)
        y_te_dd = te_dd["_y"].to_numpy(dtype=np.int64)
        dates_dd = te_dd["_h_str"].to_numpy()

        if fast:
            X_dd_b_fit, y_dd_b_fit, w_dd_b_fit = collapse_exact_xy(X_tr_dd_b, y_tr_dd, weight_power=1.0)
            X_dd_e_fit, y_dd_e_fit, w_dd_e_fit = collapse_exact_xy(X_tr_dd_e, y_tr_dd, weight_power=1.0)
        else:
            X_dd_b_fit, y_dd_b_fit, w_dd_b_fit = X_tr_dd_b, y_tr_dd, None
            X_dd_e_fit, y_dd_e_fit, w_dd_e_fit = X_tr_dd_e, y_tr_dd, None

        dd_models = [
            "ET500_all172",
            "ET500_rfecv",
            "ET500_reg",
            "RF500_tuned",
            "LightGBM_tuned",
            "XGBoost_tuned",
            "LogReg_scaled_log1p",
            "ET500_eng177",
        ]
        preds_dd: dict[str, list[np.ndarray]] = {m: [] for m in dd_models}
        dd_rfecv_cnts: list[int] = []
        for seed in seed_list:
            if fast:
                sel_dd = _select_features_fast_lazy(
                    X_tr_dd_b, y_tr_dd, seed=seed, method="mdi_et100", use_cache=use_cache, n_jobs=n_jobs
                )
            else:
                r_dd = fit_rfecv_only(X_tr_dd_b, y_tr_dd, seed=seed, use_cache=use_cache, deterministic=deterministic)
                sel_dd = r_dd.support_
            dd_rfecv_cnts.append(int(sel_dd.sum()))
            preds_dd["ET500_all172"].append(
                _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_dd_b_fit, y_dd_b_fit, {"te": X_te_dd_b}, n_classes_d, sample_weight=w_dd_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
            )
            preds_dd["ET500_rfecv"].append(
                _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_dd_b_fit[:, sel_dd], y_dd_b_fit, {"te": X_te_dd_b[:, sel_dd]}, n_classes_d, sample_weight=w_dd_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
            )
            preds_dd["ET500_reg"].append(
                _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_depth=35, random_state=seed, n_jobs=n_jobs), X_dd_b_fit, y_dd_b_fit, {"te": X_te_dd_b}, n_classes_d, sample_weight=w_dd_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
            )
            preds_dd["RF500_tuned"].append(
                _fit_predict_proba_safe(_make_estimator("rf", tuned_cfgs["RF500_tuned"], seed=seed, n_jobs=n_jobs, fast=fast), X_dd_b_fit, y_dd_b_fit, {"te": X_te_dd_b}, n_classes_d, sample_weight=w_dd_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
            )
            preds_dd["LightGBM_tuned"].append(
                _fit_predict_proba_safe(_make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs, fast=fast), X_dd_b_fit, y_dd_b_fit, {"te": X_te_dd_b}, n_classes_d, sample_weight=w_dd_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
            )
            preds_dd["XGBoost_tuned"].append(
                _fit_predict_proba_safe(_make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs, fast=fast), X_dd_b_fit, y_dd_b_fit, {"te": X_te_dd_b}, n_classes_d, sample_weight=w_dd_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
            )
            preds_dd["LogReg_scaled_log1p"].append(
                _fit_logreg_scaled(X_tr_dd_l, y_tr_dd, {"te": X_te_dd_l}, n_classes_d, seed=seed, dedup_eval=fast)["te"].argmax(axis=1)
            )
            preds_dd["ET500_eng177"].append(
                _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_dd_e_fit, y_dd_e_fit, {"te": X_te_dd_e}, n_classes_d, sample_weight=w_dd_e_fit, dedup_eval=fast)["te"].argmax(axis=1)
            )

        dd_feat_map = {
            "ET500_all172": len(base_feature_cols),
            "ET500_rfecv": int(round(float(np.mean(dd_rfecv_cnts)))),
            "ET500_reg": len(base_feature_cols),
            "RF500_tuned": len(base_feature_cols),
            "LightGBM_tuned": len(base_feature_cols),
            "XGBoost_tuned": len(base_feature_cols),
            "LogReg_scaled_log1p": len(log1p_feature_cols),
            "ET500_eng177": len(eng_feature_cols),
        }
        dd_rows, _ = _evaluate_predictions_across_windows(
            "dedup_temporal_le2016",
            [("POOLED_2017_2020", np.ones(len(y_te_dd), dtype=bool))],
            y_te_dd,
            dates_dd,
            preds_dd,
            n_classes_d,
            CANONICAL_BOOT_OFFSETS["dedup_temporal_le2016"],
            n_features_by_model=dd_feat_map,
            per_window_offsets=False,
        )
        metrics_rows.extend(dd_rows)

    # 4. Non-generic 63-family temporal ablation (excluding GENERIC_FAMILIES)
    _log_stage("non_generic_63", t0, f"seeds={seed_list}, fast={fast}")
    df_ng = df_work[~df_work["MalFamily"].isin(GENERIC_FAMILIES)].copy().reset_index(drop=True)
    kept_fams_ng = sorted(f for f in kept_fams if f not in GENERIC_FAMILIES)
    if kept_fams_ng and not df_ng.empty:
        n_classes_ng = len(kept_fams_ng)
        f2i_ng = {f: i for i, f in enumerate(kept_fams_ng)}
        df_ng["_y"] = [f2i_ng[f] for f in df_ng["MalFamily"]]
        tr_ng = df_ng[df_ng["_h_year"] <= CUTOFF_YEAR]
        te_ng = df_ng[df_ng["_h_year"] > CUTOFF_YEAR]
        if not tr_ng.empty and not te_ng.empty:
            X_tr_ng_b = tr_ng[base_feature_cols].to_numpy(dtype=np.float32)
            X_te_ng_b = te_ng[base_feature_cols].to_numpy(dtype=np.float32)
            X_tr_ng_e = tr_ng[eng_feature_cols].to_numpy(dtype=np.float32)
            X_te_ng_e = te_ng[eng_feature_cols].to_numpy(dtype=np.float32)
            X_tr_ng_l = tr_ng[log1p_feature_cols].to_numpy(dtype=np.float32)
            X_te_ng_l = te_ng[log1p_feature_cols].to_numpy(dtype=np.float32)
            y_tr_ng = tr_ng["_y"].to_numpy(dtype=np.int64)
            y_te_ng = te_ng["_y"].to_numpy(dtype=np.int64)
            dates_ng = te_ng["_h_str"].to_numpy()

            ng_models = [
                "ET500_all172",
                "ET500_rfecv",
                "ET500_reg",
                "RF500_tuned",
                "LightGBM_tuned",
                "XGBoost_tuned",
                "LogReg_scaled_log1p",
                "ET500_eng177",
                "ET500_invdup_vec_p10",
            ]
            preds_ng: dict[str, list[np.ndarray]] = {m: [] for m in ng_models}
            ng_rfecv_cnts: list[int] = []
            w_ng_vec_raw = compute_inverse_duplicate_weights(X_tr_ng_b, mode="vec", power=1.0)
            if fast:
                X_ng_b_fit, y_ng_b_fit, w_ng_b_fit = collapse_exact_xy(X_tr_ng_b, y_tr_ng, weight_power=1.0)
                X_ng_e_fit, y_ng_e_fit, w_ng_e_fit = collapse_exact_xy(X_tr_ng_e, y_tr_ng, weight_power=1.0)
                X_ng_v_fit, y_ng_v_fit, w_ng_v_fit = _collapse_xy_with_summed_weights(X_tr_ng_b, y_tr_ng, w_ng_vec_raw)
            else:
                X_ng_b_fit, y_ng_b_fit, w_ng_b_fit = X_tr_ng_b, y_tr_ng, None
                X_ng_e_fit, y_ng_e_fit, w_ng_e_fit = X_tr_ng_e, y_tr_ng, None
                X_ng_v_fit, y_ng_v_fit, w_ng_v_fit = X_tr_ng_b, y_tr_ng, w_ng_vec_raw
            for seed in seed_list:
                if fast:
                    sel_ng = _select_features_fast_lazy(
                        X_tr_ng_b, y_tr_ng, seed=seed, method="mdi_et100", use_cache=use_cache, n_jobs=n_jobs
                    )
                else:
                    r_ng = fit_rfecv_only(X_tr_ng_b, y_tr_ng, seed=seed, use_cache=use_cache, deterministic=deterministic)
                    sel_ng = r_ng.support_
                ng_rfecv_cnts.append(int(sel_ng.sum()))
                preds_ng["ET500_all172"].append(
                    _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_ng_b_fit, y_ng_b_fit, {"te": X_te_ng_b}, n_classes_ng, sample_weight=w_ng_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["ET500_rfecv"].append(
                    _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_ng_b_fit[:, sel_ng], y_ng_b_fit, {"te": X_te_ng_b[:, sel_ng]}, n_classes_ng, sample_weight=w_ng_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["ET500_reg"].append(
                    _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_depth=35, random_state=seed, n_jobs=n_jobs), X_ng_b_fit, y_ng_b_fit, {"te": X_te_ng_b}, n_classes_ng, sample_weight=w_ng_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["RF500_tuned"].append(
                    _fit_predict_proba_safe(_make_estimator("rf", tuned_cfgs["RF500_tuned"], seed=seed, n_jobs=n_jobs, fast=fast), X_ng_b_fit, y_ng_b_fit, {"te": X_te_ng_b}, n_classes_ng, sample_weight=w_ng_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["LightGBM_tuned"].append(
                    _fit_predict_proba_safe(_make_estimator("lgb", tuned_cfgs["LightGBM_tuned"], seed=seed, n_jobs=n_jobs, fast=fast), X_ng_b_fit, y_ng_b_fit, {"te": X_te_ng_b}, n_classes_ng, sample_weight=w_ng_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["XGBoost_tuned"].append(
                    _fit_predict_proba_safe(_make_estimator("xgb", tuned_cfgs["XGBoost_tuned"], seed=seed, n_jobs=n_jobs, fast=fast), X_ng_b_fit, y_ng_b_fit, {"te": X_te_ng_b}, n_classes_ng, sample_weight=w_ng_b_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["LogReg_scaled_log1p"].append(
                    _fit_logreg_scaled(X_tr_ng_l, y_tr_ng, {"te": X_te_ng_l}, n_classes_ng, seed=seed, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["ET500_eng177"].append(
                    _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_ng_e_fit, y_ng_e_fit, {"te": X_te_ng_e}, n_classes_ng, sample_weight=w_ng_e_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )
                preds_ng["ET500_invdup_vec_p10"].append(
                    _fit_predict_proba_safe(ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs), X_ng_v_fit, y_ng_v_fit, {"te": X_te_ng_b}, n_classes_ng, sample_weight=w_ng_v_fit, dedup_eval=fast)["te"].argmax(axis=1)
                )

            ng_feat_map = {
                "ET500_all172": len(base_feature_cols),
                "ET500_rfecv": int(round(float(np.mean(ng_rfecv_cnts)))),
                "ET500_reg": len(base_feature_cols),
                "RF500_tuned": len(base_feature_cols),
                "LightGBM_tuned": len(base_feature_cols),
                "XGBoost_tuned": len(base_feature_cols),
                "LogReg_scaled_log1p": len(log1p_feature_cols),
                "ET500_eng177": len(eng_feature_cols),
                "ET500_invdup_vec_p10": len(base_feature_cols),
            }
            ng_rows, _ = _evaluate_predictions_across_windows(
                "non_generic_63",
                _build_temporal_masks(te_ng),
                y_te_ng,
                dates_ng,
                preds_ng,
                n_classes_ng,
                CANONICAL_BOOT_OFFSETS["non_generic_63"],
                n_features_by_model=ng_feat_map,
                per_window_offsets=False,
            )
            metrics_rows.extend(ng_rows)

    # 5. Calibration, Rejection/AURC, Top-k, and AUT summary -> extended_rejection_aut.csv
    _log_stage("cal_rej_aut", t0, f"fast={fast}")
    rej_aut_rows: list[dict[str, Any]] = []
    cal_windows = [
        ("2017", (te_df["_h_window"] == "2017").to_numpy()),
        ("2018", (te_df["_h_window"] == "2018").to_numpy()),
        ("2019-2020", (te_df["_h_window"] == "2019-2020").to_numpy()),
        ("POOLED_2017_2020", np.ones(len(te_df), dtype=bool)),
    ]

    for mname in cal_models:
        cal_sources = [
            ("Uncalibrated", probs_temp[mname], float("nan")),
            ("TemperatureScaling_2016", probs_cal_ts2016[mname], float(np.mean(temps_2016[mname]))),
        ]
        if probs_cal_oof3[mname]:
            cal_sources.append(("OOF_Sigmoid_CV3", probs_cal_oof3[mname], float("nan")))
        for cal_name, p_list, t_mean in cal_sources:
            for wn, mask in cal_windows:
                if not mask.any():
                    continue
                yw = y_te[mask]
                cm_list = [calibration_metrics(p[mask], yw) for p in p_list]
                rej_aut_rows.append(
                    {
                        "record_type": "calibration",
                        "model": mname,
                        "calibration": cal_name,
                        "window": wn,
                        "n_rows": int(mask.sum()),
                        "nll": round(float(np.mean([c["nll"] for c in cm_list])), 6),
                        "brier": round(float(np.mean([c["brier"] for c in cm_list])), 6),
                        "ece": round(float(np.mean([c["ece"] for c in cm_list])), 6),
                        "temperature": round(t_mean, 4) if np.isfinite(t_mean) else np.nan,
                    }
                )

    # Rejection / AURC on POOLED_2017_2020 & POOLED_2017_2020_excl_SMSreg
    rej_specs = [
        ("ET500_all172", "Uncalibrated", probs_temp["ET500_all172"]),
        ("ET500_all172", "TemperatureScaling_2016", probs_cal_ts2016["ET500_all172"]),
        ("ET500_reg", "Uncalibrated", probs_temp["ET500_reg"]),
        ("RF500_tuned", "Uncalibrated", probs_temp["RF500_tuned"]),
        ("LightGBM_tuned", "Uncalibrated", probs_temp["LightGBM_tuned"]),
        ("XGBoost_tuned", "Uncalibrated", probs_temp["XGBoost_tuned"]),
        ("LogReg_scaled_log1p", "Uncalibrated", probs_temp["LogReg_scaled_log1p"]),
    ]
    rej_windows = [
        ("POOLED_2017_2020", np.ones(len(te_df), dtype=bool)),
        ("POOLED_2017_2020_excl_SMSreg", (te_df["MalFamily"] != "SMSreg").to_numpy()),
    ]
    for mname, cal_name, p_list in rej_specs:
        for wn, mask in rej_windows:
            if not mask.any():
                continue
            yw = y_te[mask]
            coll_w = is_colliding_te[mask]
            rc_runs = [
                compute_risk_coverage_and_aurc(p[mask], yw, is_colliding_mask=coll_w)
                for p in p_list
            ]
            aurc_mean = float(np.mean([r["aurc"] for r in rc_runs]))
            eaurc_mean = float(np.mean([r["e_aurc"] for r in rc_runs]))

            for idx_t, _ in enumerate(DEFAULT_TAUS):
                items = [r["tau_rows"][idx_t] for r in rc_runs]
                rej_aut_rows.append(
                    {
                        "record_type": "rejection",
                        "model": mname if cal_name == "Uncalibrated" else f"{mname} ({cal_name})",
                        "calibration": cal_name,
                        "window": wn,
                        "threshold_kind": "tau",
                        "tau": items[0]["tau"],
                        "target_coverage": np.nan,
                        "coverage": round(float(np.mean([x["coverage"] for x in items])), 6),
                        "n_retained": int(round(float(np.mean([x["n_retained"] for x in items])))),
                        "retained_acc": _round_or_nan(_safe_nanmean([x["retained_acc"] for x in items]), 4),
                        "retained_mf1_present": _round_or_nan(_safe_nanmean([x["retained_mf1_present"] for x in items]), 4),
                        "colliding_acc": _round_or_nan(_safe_nanmean([x["colliding_acc"] for x in items]), 4),
                        "unseen_acc": _round_or_nan(_safe_nanmean([x["unseen_acc"] for x in items]), 4),
                        "n_colliding_retained": int(round(float(np.mean([x["n_colliding_retained"] for x in items])))),
                        "n_unseen_retained": int(round(float(np.mean([x["n_unseen_retained"] for x in items])))),
                        "aurc": round(aurc_mean, 6),
                        "e_aurc": round(eaurc_mean, 6),
                    }
                )
            for idx_c, _ in enumerate(DEFAULT_COVERAGES):
                items = [r["coverage_rows"][idx_c] for r in rc_runs]
                rej_aut_rows.append(
                    {
                        "record_type": "rejection",
                        "model": mname if cal_name == "Uncalibrated" else f"{mname} ({cal_name})",
                        "calibration": cal_name,
                        "window": wn,
                        "threshold_kind": "coverage_target",
                        "tau": round(float(np.mean([x["tau"] for x in items])), 6),
                        "target_coverage": items[0]["target_coverage"],
                        "coverage": round(float(np.mean([x["coverage"] for x in items])), 6),
                        "n_retained": int(round(float(np.mean([x["n_retained"] for x in items])))),
                        "retained_acc": _round_or_nan(_safe_nanmean([x["retained_acc"] for x in items]), 4),
                        "retained_mf1_present": _round_or_nan(_safe_nanmean([x["retained_mf1_present"] for x in items]), 4),
                        "colliding_acc": _round_or_nan(_safe_nanmean([x["colliding_acc"] for x in items]), 4),
                        "unseen_acc": _round_or_nan(_safe_nanmean([x["unseen_acc"] for x in items]), 4),
                        "n_colliding_retained": int(round(float(np.mean([x["n_colliding_retained"] for x in items])))),
                        "n_unseen_retained": int(round(float(np.mean([x["n_unseen_retained"] for x in items])))),
                        "aurc": round(aurc_mean, 6),
                        "e_aurc": round(eaurc_mean, 6),
                    }
                )

    # Top-k vs train-prior baseline
    for mname in temporal_model_names:
        for wn, mask in rej_windows:
            if not mask.any():
                continue
            yw = y_te[mask]
            tk_list = [
                compute_topk_accuracy(p[mask], yw, ks=DEFAULT_KS, y_train=y_tr)
                for p in probs_temp[mname]
            ]
            rej_aut_rows.append(
                {
                    "record_type": "topk",
                    "model": mname,
                    "window": wn,
                    "n_rows": int(mask.sum()),
                    "top1_acc": round(float(np.mean([t["top1"] for t in tk_list])), 4),
                    "top3_acc": round(float(np.mean([t["top3"] for t in tk_list])), 4),
                    "top5_acc": round(float(np.mean([t["top5"] for t in tk_list])), 4),
                    "prior_top1_acc": round(float(tk_list[0]["prior_top1"]), 4),
                    "prior_top3_acc": round(float(tk_list[0]["prior_top3"]), 4),
                    "prior_top5_acc": round(float(tk_list[0]["prior_top5"]), 4),
                }
            )

    # Window-weighted AUT across [2017, 2018, 2019-2020] for scopes: all, excl_SMSreg, excl_6_15_2018
    aut_scopes = [
        ("all", np.ones(len(te_df), dtype=bool)),
        ("excl_SMSreg", (te_df["MalFamily"] != "SMSreg").to_numpy()),
        ("excl_6_15_2018", (te_df["_h_str"] != "6/15/2018").to_numpy()),
    ]
    for scope_idx, (scope_name, scope_mask) in enumerate(aut_scopes):
        sub_wins: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for w_idx, wn in enumerate(AUT_WINDOWS):
            w_mask = scope_mask & (te_df["_h_window"] == wn).to_numpy()
            if not w_mask.any():
                continue
            yw = y_te[w_mask]
            pres_w = np.unique(yw).astype(np.int64)
            bw_w, _ = build_date_cluster_boot_weights(
                dates_te[w_mask], BOOT_SEED + CANONICAL_BOOT_OFFSETS["aut"] + scope_idx * 10 + w_idx
            )
            sub_wins.append((wn, w_mask, yw, pres_w, bw_w))

        if not sub_wins:
            continue

        win_counts = np.array([int(m.sum()) for _, m, _, _, _ in sub_wins], dtype=np.float64)
        # Collect per-seed point metrics and bootstrap draws for each sub-window
        pt_acc: dict[str, list[list[float]]] = {m: [] for m in temporal_model_names}
        pt_kappa: dict[str, list[list[float]]] = {m: [] for m in temporal_model_names}
        pt_mf1: dict[str, list[list[float]]] = {m: [] for m in temporal_model_names}
        boot_acc: dict[str, list[list[np.ndarray]]] = {m: [] for m in temporal_model_names}
        boot_kappa: dict[str, list[list[np.ndarray]]] = {m: [] for m in temporal_model_names}
        boot_mf1: dict[str, list[list[np.ndarray]]] = {m: [] for m in temporal_model_names}

        for s_i in range(len(seed_list)):
            for _, w_mask, yw, pres_w, bw_w in sub_wins:
                preds_w = {m: preds_temp[m][s_i][w_mask] for m in temporal_model_names}
                b_res_w, _, _ = bootstrap_from_weights(yw, preds_w, n_classes, pres_w, bw_w)
                for m in temporal_model_names:
                    acc_v, kap_v, _, mf1_v, _ = point_metrics(yw, preds_w[m], n_classes, pres_w)
                    if len(pt_acc[m]) <= s_i:
                        pt_acc[m].append([])
                        pt_kappa[m].append([])
                        pt_mf1[m].append([])
                        boot_acc[m].append([])
                        boot_kappa[m].append([])
                        boot_mf1[m].append([])
                    pt_acc[m][s_i].append(acc_v)
                    pt_kappa[m][s_i].append(kap_v)
                    pt_mf1[m][s_i].append(mf1_v)
                    boot_acc[m][s_i].append(b_res_w[m][:, 0])
                    boot_kappa[m][s_i].append(b_res_w[m][:, 1])
                    boot_mf1[m][s_i].append(b_res_w[m][:, 3])

        for weighting in ("equal_span", "sample_weighted"):
            if len(sub_wins) == 1:
                aut_w = np.array([1.0], dtype=np.float64)
            elif weighting == "equal_span":
                # Trapezoidal weights match compute_aut(..., weighting="equal_span")
                aut_w = np.ones(len(sub_wins), dtype=np.float64)
                aut_w[0] = 0.5
                aut_w[-1] = 0.5
                aut_w /= float(len(sub_wins) - 1)
            else:
                aut_w = win_counts / win_counts.sum()

            for m in temporal_model_names:
                acc_seeds = [compute_aut(pt_acc[m][s_i], win_counts, weighting=weighting) for s_i in range(len(seed_list))]
                kap_seeds = [compute_aut(pt_kappa[m][s_i], win_counts, weighting=weighting) for s_i in range(len(seed_list))]
                mf1_seeds = [compute_aut(pt_mf1[m][s_i], win_counts, weighting=weighting) for s_i in range(len(seed_list))]

                acc_boot_avg = np.mean([np.column_stack(boot_acc[m][s_i]) @ aut_w for s_i in range(len(seed_list))], axis=0)
                kap_boot_avg = np.mean([np.column_stack(boot_kappa[m][s_i]) @ aut_w for s_i in range(len(seed_list))], axis=0)
                mf1_boot_avg = np.mean([np.column_stack(boot_mf1[m][s_i]) @ aut_w for s_i in range(len(seed_list))], axis=0)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    acc_lo, acc_hi = np.nanpercentile(acc_boot_avg, [2.5, 97.5])
                    kap_lo, kap_hi = np.nanpercentile(kap_boot_avg, [2.5, 97.5])
                    mf1_lo, mf1_hi = np.nanpercentile(mf1_boot_avg, [2.5, 97.5])

                rej_aut_rows.append(
                    {
                        "record_type": "aut",
                        "model": m,
                        "scope": scope_name,
                        "weighting": weighting,
                        "n_rows": int(win_counts.sum()),
                        "aut_acc": round(float(np.mean(acc_seeds)), 4),
                        "aut_acc_std": round(float(np.std(acc_seeds, ddof=1)), 4) if len(acc_seeds) > 1 else np.nan,
                        "aut_acc_date_ci_lo": round(float(acc_lo), 4),
                        "aut_acc_date_ci_hi": round(float(acc_hi), 4),
                        "aut_kappa": round(float(np.mean(kap_seeds)), 4),
                        "aut_kappa_std": round(float(np.std(kap_seeds, ddof=1)), 4) if len(kap_seeds) > 1 else np.nan,
                        "aut_kappa_date_ci_lo": round(float(kap_lo), 4),
                        "aut_kappa_date_ci_hi": round(float(kap_hi), 4),
                        "aut_mf1_present": round(float(np.mean(mf1_seeds)), 4),
                        "aut_mf1_present_std": round(float(np.std(mf1_seeds, ddof=1)), 4) if len(mf1_seeds) > 1 else np.nan,
                        "aut_mf1_present_date_ci_lo": round(float(mf1_lo), 4),
                        "aut_mf1_present_date_ci_hi": round(float(mf1_hi), 4),
                    }
                )

    metrics_df = pd.DataFrame(metrics_rows)
    rej_aut_df = pd.DataFrame(rej_aut_rows)

    if write_outputs:
        tables_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(tables_dir / "extended_metrics_summary.csv", index=False)
        rej_aut_df.to_csv(tables_dir / "extended_rejection_aut.csv", index=False)

    _log_stage("done", t0, f"metrics={len(metrics_df)}, rej_aut={len(rej_aut_df)}")
    return metrics_df, rej_aut_df


def run_extended_benchmark(
    use_cache: bool = True,
    deterministic: bool = False,
    seeds: Sequence[int] | None = None,
    n_jobs: int = -1,
    rfecv_step: int = 10,
    write_outputs: bool = True,
    fast: bool = False,
    tables_dir: Path = TABLES_DIR,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load KronoDroid clean base, apply <=2016 cutoff filter, and run the extended benchmark."""
    df_base, base_feature_cols = load_clean_base()
    df_shared, kept_fams = apply_cutoff_filter(df_base, CUTOFF_YEAR)
    return run_extended_benchmark_on_frame(
        df_shared,
        base_feature_cols,
        kept_fams,
        use_cache=use_cache,
        deterministic=deterministic,
        seeds=seeds,
        n_jobs=n_jobs,
        rfecv_step=rfecv_step,
        write_outputs=write_outputs,
        tables_dir=tables_dir,
        fast=fast,
        cache_dir=cache_dir,
    )


def _parse_seed_tokens(tokens: Sequence[str] | None) -> list[int] | None:
    if not tokens:
        return None
    out: list[int] = []
    for tok in tokens:
        for part in str(tok).split(","):
            part = part.strip()
            if part:
                out.append(int(part))
    return out or None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the extended KronoDroid drift-resilient benchmark.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Optional seed list (space- or comma-separated, e.g. --seeds 42 or --seeds 42 43). Default: 42..51.",
    )
    cache_grp = parser.add_mutually_exclusive_group()
    cache_grp.add_argument(
        "--cache-rfecv",
        dest="cache_rfecv",
        action="store_true",
        default=None,
        help="Enable RFECV disk caching under results/cache/ (default).",
    )
    cache_grp.add_argument(
        "--no-cache-rfecv",
        dest="cache_rfecv",
        action="store_false",
        help="Disable RFECV disk caching.",
    )
    parser.add_argument(
        "--deterministic-rfecv",
        action="store_true",
        default=False,
        help="Force n_jobs=1 on RFECV estimators for deterministic curves.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs for tree/boosting estimators (default: -1).",
    )
    parser.add_argument(
        "--rfecv-step",
        type=int,
        default=10,
        help="Elimination step size for extended time-ordered RFECV ablations (default: 10).",
    )
    parser.add_argument(
        "--skip-write",
        action="store_true",
        default=False,
        help="Run without writing results/tables/extended_*.csv.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Use exact duplicate collapsing, dedup eval, max_bin=64 XGB, MDI feature selection, and skip slow GBDT OOF_Sigmoid_CV3 refits.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    use_cache = os.environ.get("FAMDRIFT_CACHE_RFECV", "1") != "0" if args.cache_rfecv is None else bool(args.cache_rfecv)
    det = bool(args.deterministic_rfecv) or (os.environ.get("FAMDRIFT_DETERMINISTIC_RFECV", "0") == "1")
    seeds = _parse_seed_tokens(args.seeds)
    metrics_df, rej_aut_df = run_extended_benchmark(
        use_cache=use_cache,
        deterministic=det,
        seeds=seeds,
        n_jobs=int(args.n_jobs),
        rfecv_step=int(args.rfecv_step),
        write_outputs=not bool(args.skip_write),
        fast=bool(args.fast),
    )
    print(
        f"Extended benchmark complete: {len(metrics_df)} metric rows, "
        f"{len(rej_aut_df)} calibration/rejection/topk/AUT rows."
    )


if __name__ == "__main__":
    main()

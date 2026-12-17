"""Shared evaluation metrics, date-clustered bootstrap, decomposition, and split utilities."""

from __future__ import annotations

from collections.abc import Sequence
import warnings

import numpy as np
import scipy.sparse as sp

try:
    from data_prep import row_bytes_keys
except ImportError:  # pragma: no cover
    from src.data_prep import row_bytes_keys

N_BOOT: int = 1000
BOOT_SEED: int = 20261212

# Unified bootstrap offsets for extended_* outputs (kept separate from baseline +777/+888/+999/+6150/+5777).
CANONICAL_BOOT_OFFSETS: dict[str, int] = {
    "temporal_le2016": 10000,
    "random_70_30": 10100,
    "dedup_temporal_le2016": 10200,
    "dedup_random_70_30": 10300,
    "non_generic_63": 10400,
    "2017": 10001,
    "2018": 10002,
    "2019-2020": 10003,
    "2018_excl_6_15_2018": 10004,
    "POOLED_2017_2020": 10005,
    "POOLED_2017_2020_excl_6_15_2018": 10006,
    "POOLED_2017_2020_excl_SMSreg": 10007,
    "aut": 10500,
}


def cm_metrics(
    cm: np.ndarray,
    present_labels: np.ndarray | Sequence[int],
) -> tuple[float, float, float, float, float]:
    """Return (acc, kappa, weighted_f1, macro_f1_present, test_majority_acc) in % from C x C CM."""
    n = float(cm.sum())
    if n <= 0.0:
        nan = float("nan")
        return nan, nan, nan, nan, nan

    pres = np.asarray(present_labels, dtype=np.intp)
    row_sums = cm.sum(axis=1).astype(np.float64)
    col_sums = cm.sum(axis=0).astype(np.float64)
    tp = np.diag(cm).astype(np.float64)

    acc = float(tp.sum() / n)
    pe = float(np.dot(row_sums, col_sums) / (n * n))
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0

    denom = 2.0 * tp + (col_sums - tp) + (row_sums - tp)
    f1_c = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0)
    wf1 = float(np.dot(f1_c, row_sums) / n)
    mf1 = float(f1_c[pres].mean()) if len(pres) > 0 else float("nan")
    maj_acc = float(row_sums.max() / n)
    return 100.0 * acc, 100.0 * kappa, 100.0 * wf1, 100.0 * mf1, 100.0 * maj_acc


def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    present_labels: np.ndarray | Sequence[int],
) -> tuple[float, float, float, float, float]:
    """Compute (acc, kappa, weighted_f1, macro_f1_present, test_majority_acc) in % using int64 pair indexing."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n_cls = int(n_classes)
    pair_idx = yt * np.int64(n_cls) + yp
    cm = np.bincount(pair_idx, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    return cm_metrics(cm, present_labels)


def build_date_cluster_boot_weights(
    date_strs: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT,
) -> tuple[np.ndarray, int]:
    """Resample distinct HighestModDate strings with replacement and map back to row weights."""
    _, inv = np.unique(date_strs, return_inverse=True)
    n_dates = int(inv.max() + 1)
    rng = np.random.default_rng(seed)
    date_mult = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=n_boot).astype(np.float64)
    row_weights = date_mult[:, inv]
    return row_weights, n_dates


def build_shared_date_cluster_mult(
    all_date_strs: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw one shared cluster-multinomial table over all unique dates for cross-seed consistent bootstrap."""
    _, inv = np.unique(all_date_strs, return_inverse=True)
    n_dates = int(inv.max() + 1)
    rng = np.random.default_rng(seed)
    date_mult = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=n_boot).astype(np.float64)
    return date_mult, inv, n_dates


def _cm_metrics_batch(cm: np.ndarray, pres: np.ndarray) -> np.ndarray:
    """Compute (B, 4) [acc, kappa, wf1, mf1_present] in % from batched (B, C, C) confusion matrices."""
    n_boot = cm.shape[0]
    row_sums = cm.sum(axis=2)
    col_sums = cm.sum(axis=1)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    n = row_sums.sum(axis=1)
    valid = n > 0.0

    acc = np.divide(tp.sum(axis=1), n, out=np.full(n_boot, np.nan, dtype=np.float64), where=valid)
    dot_rc = np.einsum("bc,bc->b", row_sums, col_sums)
    pe = np.divide(dot_rc, n * n, out=np.full(n_boot, np.nan, dtype=np.float64), where=valid)
    pe_lt1 = valid & (pe < 1.0)
    kappa = np.where(
        valid,
        np.where(pe_lt1, (acc - pe) / np.where(pe_lt1, 1.0 - pe, 1.0), 0.0),
        np.nan,
    )

    denom = 2.0 * tp + (col_sums - tp) + (row_sums - tp)
    f1_c = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0.0)
    wf1 = np.divide(
        np.einsum("bc,bc->b", f1_c, row_sums),
        n,
        out=np.full(n_boot, np.nan, dtype=np.float64),
        where=valid,
    )

    if len(pres) > 0:
        active_mask = row_sums[:, pres] > 0.0
        active_count = active_mask.sum(axis=1)
        f1_sum = np.where(active_mask, f1_c[:, pres], 0.0).sum(axis=1)
        mf1 = np.divide(
            f1_sum,
            active_count,
            out=np.full(n_boot, np.nan, dtype=np.float64),
            where=active_count > 0,
        )
    else:
        mf1 = np.full(n_boot, np.nan, dtype=np.float64)

    res = np.empty((n_boot, 4), dtype=np.float64)
    res[:, 0] = 100.0 * acc
    res[:, 1] = 100.0 * kappa
    res[:, 2] = 100.0 * wf1
    res[:, 3] = 100.0 * mf1
    return res


def bootstrap_from_weights(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    n_classes: int,
    present_labels: np.ndarray | Sequence[int],
    boot_weights: np.ndarray,
    train_maj_cls: int = 0,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Return (model -> (B, 4) [acc, kappa, wf1, mf1], (B,) test_maj_acc, (B,) train_maj_acc)."""
    bw = np.asarray(boot_weights, dtype=np.float64)
    if bw.ndim != 2:
        raise ValueError(f"boot_weights must be 2D (n_boot, n_samples), got shape {bw.shape}")
    n_boot, n_samples = bw.shape

    yt = np.asarray(y_true, dtype=np.int64)
    if yt.shape != (n_samples,):
        raise ValueError(f"y_true shape {yt.shape} does not match boot_weights n_samples={n_samples}")

    n_cls = int(n_classes)
    cc = n_cls * n_cls
    pres = np.asarray(present_labels, dtype=np.intp)

    # Hoist true-label bootstrap counts and majority baselines once across all models.
    indptr = np.arange(n_samples + 1, dtype=np.int64)
    ones = np.ones(n_samples, dtype=np.float64)
    y_ind = sp.csr_matrix((ones, yt, indptr), shape=(n_samples, n_cls))
    y_ind.indptr = y_ind.indptr.astype(np.int64, copy=False)
    y_ind.indices = y_ind.indices.astype(np.int64, copy=False)

    true_counts = np.asarray(bw @ y_ind, dtype=np.float64)
    w_sum = true_counts.sum(axis=1)
    valid_w = w_sum > 0.0
    test_maj_arr = 100.0 * np.divide(
        true_counts.max(axis=1),
        w_sum,
        out=np.full(n_boot, np.nan, dtype=np.float64),
        where=valid_w,
    )
    train_maj_arr = 100.0 * np.divide(
        true_counts[:, int(train_maj_cls)],
        w_sum,
        out=np.full(n_boot, np.nan, dtype=np.float64),
        where=valid_w,
    )

    out: dict[str, np.ndarray] = {}
    for model_name, y_pred in preds_by_model.items():
        yp = np.asarray(y_pred, dtype=np.int64)
        if yp.shape != (n_samples,):
            raise ValueError(f"pred shape {yp.shape} for {model_name!r} does not match n_samples={n_samples}")
        pair_idx = yt * np.int64(n_cls) + yp
        p_mat = sp.csr_matrix((ones, pair_idx, indptr), shape=(n_samples, cc))
        p_mat.indptr = p_mat.indptr.astype(np.int64, copy=False)
        p_mat.indices = p_mat.indices.astype(np.int64, copy=False)
        cm = np.asarray(bw @ p_mat, dtype=np.float64).reshape(n_boot, n_cls, n_cls)
        out[model_name] = _cm_metrics_batch(cm, pres)

    return out, test_maj_arr, train_maj_arr


def seen_unseen_decomposition(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Decompose test accuracy into unseen-vector accuracy and seen-vector accuracy lift."""
    yt = np.asarray(y_te)
    yp = np.asarray(y_pred)
    n_te = len(yt)
    if n_te == 0:
        nan = float("nan")
        return {
            "n_test": 0.0,
            "s_pct": nan,
            "a_s_pct": nan,
            "a_u_pct": nan,
            "acc_pct": nan,
            "term_au_pct": nan,
            "term_seen_lift_pct": nan,
        }

    tr_keys = set(row_bytes_keys(X_tr))
    te_keys = row_bytes_keys(X_te)
    is_seen = np.array([k in tr_keys for k in te_keys], dtype=bool)
    n_seen = int(is_seen.sum())
    s = n_seen / n_te
    a_s = 100.0 * float((yt[is_seen] == yp[is_seen]).mean()) if n_seen > 0 else float("nan")
    a_u = 100.0 * float((yt[~is_seen] == yp[~is_seen]).mean()) if n_seen < n_te else float("nan")
    acc = 100.0 * float((yt == yp).mean())
    seen_lift = s * (a_s - a_u) if (not np.isnan(a_s) and not np.isnan(a_u)) else 0.0
    return {
        "n_test": float(n_te),
        "s_pct": 100.0 * s,
        "a_s_pct": a_s,
        "a_u_pct": a_u,
        "acc_pct": acc,
        "term_au_pct": a_u,
        "term_seen_lift_pct": seen_lift,
    }


def get_expanding_temporal_splits(years: np.ndarray | Sequence[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 3 expanding time-ordered CV index splits: (<=2012->2013, <=2013->2014, <=2014->2015|2016)."""
    yrs = np.asarray(years, dtype=np.int64)
    return [
        (np.flatnonzero(yrs <= 2012), np.flatnonzero(yrs == 2013)),
        (np.flatnonzero(yrs <= 2013), np.flatnonzero(yrs == 2014)),
        (np.flatnonzero(yrs <= 2014), np.flatnonzero((yrs == 2015) | (yrs == 2016))),
    ]


def aggregate_seed_and_boot_metrics(
    pts: Sequence[Sequence[float]] | np.ndarray,
    boot_draws_list: Sequence[np.ndarray] | np.ndarray,
    round_digits: int | None = 4,
) -> dict[str, float]:
    """Aggregate per-seed point metrics and date-cluster bootstrap draws into mean, ddof=1 std, and 95% CI bounds."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] < 4:
        raise ValueError(f"pts must have shape (n_seeds, >=4), got {pts_arr.shape}")
    pts_4 = pts_arr[:, :4]

    boot_arr = np.asarray(boot_draws_list, dtype=np.float64)
    if boot_arr.ndim == 3:
        if boot_arr.shape[2] < 4:
            raise ValueError(f"boot_draws_list must have >=4 metric columns, got {boot_arr.shape}")
        db_avg = np.mean(boot_arr[:, :, :4], axis=0)
    elif boot_arr.ndim == 2:
        if boot_arr.shape[1] < 4:
            raise ValueError(f"boot_draws_list must have >=4 metric columns, got {boot_arr.shape}")
        db_avg = boot_arr[:, :4]
    else:
        raise ValueError(f"boot_draws_list must be 2D or 3D, got shape {boot_arr.shape}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_lo = np.nanpercentile(db_avg, 2.5, axis=0)
        d_hi = np.nanpercentile(db_avg, 97.5, axis=0)

    def _fmt(val: float) -> float:
        if np.isnan(val):
            return float("nan")
        return round(float(val), round_digits) if round_digits is not None else float(val)

    metric_names = ("acc", "kappa", "wf1", "mf1_present")
    out: dict[str, float] = {}
    n_seeds = pts_4.shape[0]
    for idx, name in enumerate(metric_names):
        col = pts_4[:, idx]
        mean_val = float(np.mean(col))
        std_val = float(np.std(col, ddof=1)) if n_seeds > 1 else float("nan")
        out[f"{name}_mean"] = _fmt(mean_val)
        out[f"{name}_std"] = _fmt(std_val)
        out[f"{name}_date_ci_lo"] = _fmt(float(d_lo[idx]))
        out[f"{name}_date_ci_hi"] = _fmt(float(d_hi[idx]))
    return out

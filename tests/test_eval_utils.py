"""Unit tests for shared evaluation metrics, bootstrap, decomposition, features, and sample weights."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import data_prep, eval_utils


def _reference_bootstrap_from_weights(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    n_classes: int,
    present_labels: np.ndarray,
    boot_weights: np.ndarray,
    train_maj_cls: int = 0,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Pure-Python np.bincount reference matching the original bootstrap algorithm."""
    n_boot = boot_weights.shape[0]
    pres_list = [int(c) for c in present_labels]
    yt = np.asarray(y_true, dtype=np.int64)

    test_maj = np.empty(n_boot, dtype=np.float64)
    train_maj = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = boot_weights[b]
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            test_maj[b] = float("nan")
            train_maj[b] = float("nan")
        else:
            tc = np.bincount(yt, weights=w, minlength=n_classes)
            test_maj[b] = 100.0 * float(tc.max() / w_sum)
            train_maj[b] = 100.0 * float(tc[train_maj_cls] / w_sum)

    out: dict[str, np.ndarray] = {}
    for model_name, y_pred in preds_by_model.items():
        yp = np.asarray(y_pred, dtype=np.int64)
        pair_idx = yt * n_classes + yp
        res = np.empty((n_boot, 4), dtype=np.float64)
        for b in range(n_boot):
            w = boot_weights[b]
            cm = np.bincount(pair_idx, weights=w, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
            row_sums = cm.sum(axis=1)
            active_present = [c for c in pres_list if row_sums[c] > 0.0]
            res[b] = eval_utils.cm_metrics(cm, active_present)[:4]
        out[model_name] = res
    return out, test_maj, train_maj


def test_bootstrap_from_weights_parity_and_edge_cases() -> None:
    rng = np.random.default_rng(12345)
    n_classes = 8
    n_samples = 140

    # Classes 6 and 7 appear only on one rare date so some bootstrap draws omit them.
    y_true = rng.integers(0, 6, size=n_samples, dtype=np.int64)
    y_true[-6:] = [6, 6, 6, 7, 7, 7]
    date_strs = np.array([f"2018-01-{1 + (i % 12):02d}" for i in range(n_samples)])
    date_strs[-6:] = "2018-06-15"

    preds = {
        "m1": rng.integers(0, n_classes, size=n_samples, dtype=np.int64),
        "m2": np.where(rng.random(n_samples) < 0.55, y_true, rng.integers(0, n_classes, size=n_samples)),
    }
    present_labels = np.unique(y_true)
    bw, n_dates = eval_utils.build_date_cluster_boot_weights(date_strs, seed=99, n_boot=35)
    assert n_dates == 13
    assert bw.shape == (35, n_samples)

    # Inject edge-case draws: (1) all-zero weights, (2) draw omitting all rare classes [6, 7].
    bw_edge = bw.copy()
    bw_edge[0, :] = 0.0
    bw_edge[1, y_true >= 6] = 0.0
    bw_edge[1, y_true < 6] = 1.0

    train_maj_cls = 2
    vec_out, vec_test_maj, vec_train_maj = eval_utils.bootstrap_from_weights(
        y_true, preds, n_classes, present_labels, bw_edge, train_maj_cls=train_maj_cls
    )
    ref_out, ref_test_maj, ref_train_maj = _reference_bootstrap_from_weights(
        y_true, preds, n_classes, present_labels, bw_edge, train_maj_cls=train_maj_cls
    )

    np.testing.assert_allclose(vec_test_maj, ref_test_maj, atol=1e-10, rtol=0.0, equal_nan=True)
    np.testing.assert_allclose(vec_train_maj, ref_train_maj, atol=1e-10, rtol=0.0, equal_nan=True)
    assert np.isnan(vec_test_maj[0]) and np.isnan(vec_train_maj[0])

    for m in preds:
        np.testing.assert_allclose(vec_out[m], ref_out[m], atol=1e-10, rtol=0.0, equal_nan=True)
        assert np.all(np.isnan(vec_out[m][0]))

    # Explicitly verify all-omitted rare present_labels -> NaN mf1_present while acc/kappa/wf1 remain finite.
    rare_out, _, _ = eval_utils.bootstrap_from_weights(
        y_true, preds, n_classes, np.array([6, 7]), bw_edge[1:2], train_maj_cls=train_maj_cls
    )
    assert np.all(np.isfinite(rare_out["m1"][0, :3]))
    assert np.isnan(rare_out["m1"][0, 3])


def test_bootstrap_from_weights_validation_errors() -> None:
    with pytest.raises(ValueError, match="2D"):
        eval_utils.bootstrap_from_weights(np.array([0, 1]), {"m": np.array([0, 1])}, 2, [0, 1], np.ones(2))
    with pytest.raises(ValueError, match="y_true shape"):
        eval_utils.bootstrap_from_weights(np.array([0]), {"m": np.array([0, 1])}, 2, [0, 1], np.ones((2, 2)))
    with pytest.raises(ValueError, match="pred shape"):
        eval_utils.bootstrap_from_weights(np.array([0, 1]), {"m": np.array([0])}, 2, [0, 1], np.ones((2, 2)))


def test_cm_metrics_and_point_metrics_sklearn_parity_and_edge_cases() -> None:
    rng = np.random.default_rng(7)
    n_classes = 7
    y_true = rng.choice([0, 1, 3, 5], size=95, p=[0.4, 0.3, 0.2, 0.1])
    y_pred = rng.integers(0, n_classes, size=95)
    present_labels = np.array([0, 1, 3, 5])

    acc, kappa, wf1, mf1, maj = eval_utils.point_metrics(y_true, y_pred, n_classes, present_labels)
    assert acc == pytest.approx(100.0 * accuracy_score(y_true, y_pred), abs=1e-10)
    assert kappa == pytest.approx(100.0 * cohen_kappa_score(y_true, y_pred), abs=1e-10)
    assert wf1 == pytest.approx(100.0 * f1_score(y_true, y_pred, average="weighted", zero_division=0), abs=1e-10)
    assert mf1 == pytest.approx(
        100.0 * f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0), abs=1e-10
    )
    expected_maj = 100.0 * np.bincount(y_true).max() / len(y_true)
    assert maj == pytest.approx(expected_maj, abs=1e-10)

    # pe == 1.0 edge case (single constant class predicted perfectly -> kappa == 0.0)
    y_const = np.zeros(10, dtype=np.int64)
    acc_c, kap_c, wf1_c, mf1_c, maj_c = eval_utils.point_metrics(y_const, y_const, 3, [0])
    assert (acc_c, kap_c, wf1_c, mf1_c, maj_c) == (100.0, 0.0, 100.0, 100.0, 100.0)

    # Empty CM and empty present_labels edge cases
    assert all(np.isnan(v) for v in eval_utils.cm_metrics(np.zeros((3, 3)), [0]))
    _, _, _, mf1_empty, _ = eval_utils.point_metrics(y_const, y_const, 3, [])
    assert np.isnan(mf1_empty)

    # int64 overflow safety: n_classes * n_classes = 90_000 > int16 max (32_767)
    yt_i16 = np.array([290, 291, 290, 292], dtype=np.int16)
    yp_i16 = np.array([290, 292, 290, 292], dtype=np.int16)
    acc_o, _, _, mf1_o, _ = eval_utils.point_metrics(yt_i16, yp_i16, 300, [290, 291, 292])
    assert acc_o == pytest.approx(75.0, abs=1e-10)
    assert np.isfinite(mf1_o)

    bw_i16 = np.ones((2, 4), dtype=np.float64)
    b_o, tm_o, trm_o = eval_utils.bootstrap_from_weights(
        yt_i16, {"m": yp_i16}, 300, np.array([290, 291, 292]), bw_i16, train_maj_cls=290
    )
    assert np.allclose(b_o["m"][:, 0], 75.0)
    assert np.allclose(tm_o, 50.0)
    assert np.allclose(trm_o, 50.0)


def test_seen_unseen_decomposition_identity_and_boundaries() -> None:
    rng = np.random.default_rng(11)
    X_tr = rng.integers(0, 10, size=(12, 6)).astype(np.float32)

    # 0 < s < 1: 4 seen rows + 6 unseen rows
    X_unseen = (rng.integers(50, 80, size=(6, 6))).astype(np.float32)
    X_te = np.vstack([X_tr[:4], X_unseen])
    y_te = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    y_pred = np.array([0, 1, 2, 1, 1, 0, 0, 2, 1, 1])  # 3/4 seen correct (75%), 2/6 unseen correct (33.33%)

    dec = eval_utils.seen_unseen_decomposition(X_tr, X_te, y_te, y_pred)
    assert dec["n_test"] == 10.0
    assert dec["s_pct"] == pytest.approx(40.0)
    assert dec["a_s_pct"] == pytest.approx(75.0)
    assert dec["a_u_pct"] == pytest.approx(100.0 * 2.0 / 6.0)
    assert dec["acc_pct"] == pytest.approx(50.0)
    assert dec["term_au_pct"] == pytest.approx(dec["a_u_pct"])
    assert dec["acc_pct"] == pytest.approx(dec["term_au_pct"] + dec["term_seen_lift_pct"], abs=1e-12)

    # s == 0.0 (all unseen)
    dec_0 = eval_utils.seen_unseen_decomposition(X_tr, X_unseen, y_te[:6], y_pred[:6])
    assert dec_0["s_pct"] == 0.0
    assert np.isnan(dec_0["a_s_pct"])
    assert dec_0["a_u_pct"] == pytest.approx(dec_0["acc_pct"])
    assert dec_0["term_seen_lift_pct"] == 0.0

    # s == 1.0 (all seen)
    dec_1 = eval_utils.seen_unseen_decomposition(X_tr, X_tr[:4], y_te[:4], y_pred[:4])
    assert dec_1["s_pct"] == 100.0
    assert dec_1["a_s_pct"] == pytest.approx(dec_1["acc_pct"])
    assert np.isnan(dec_1["a_u_pct"])
    assert np.isnan(dec_1["term_au_pct"])
    assert dec_1["term_seen_lift_pct"] == 0.0

    # Empty test set
    dec_empty = eval_utils.seen_unseen_decomposition(X_tr, X_tr[:0], y_te[:0], y_pred[:0])
    assert dec_empty["n_test"] == 0.0
    assert np.isnan(dec_empty["acc_pct"])


def test_expanding_temporal_splits_and_aggregation() -> None:
    years = np.array([2015, 2008, 2013, 2017, 2014, 2012, 2016, 2011])
    splits = eval_utils.get_expanding_temporal_splits(years)
    assert len(splits) == 3

    expected = [
        (np.array([1, 5, 7]), np.array([2])),
        (np.array([1, 2, 5, 7]), np.array([4])),
        (np.array([1, 2, 4, 5, 7]), np.array([0, 6])),
    ]
    for (tr, va), (exp_tr, exp_va) in zip(splits, expected):
        np.testing.assert_array_equal(tr, exp_tr)
        np.testing.assert_array_equal(va, exp_va)
        assert years[tr].max() < years[va].min()
        assert 3 not in tr and 3 not in va  # 2017 (>2016) excluded

    pts = np.array([
        [40.0, 20.0, 35.0, 15.0, 50.0],
        [44.0, 24.0, 39.0, 19.0, 50.0],
        [42.0, 22.0, 37.0, 17.0, 50.0],
    ])
    rng = np.random.default_rng(5)
    boot_3d = rng.normal(loc=42.0, scale=2.0, size=(3, 40, 4))
    agg = eval_utils.aggregate_seed_and_boot_metrics(pts, boot_3d, round_digits=4)
    db_avg = boot_3d.mean(axis=0)
    assert agg["acc_mean"] == pytest.approx(42.0)
    assert agg["acc_std"] == pytest.approx(2.0)
    assert agg["kappa_date_ci_lo"] == pytest.approx(round(float(np.percentile(db_avg[:, 1], 2.5)), 4))
    assert agg["mf1_present_date_ci_hi"] == pytest.approx(round(float(np.percentile(db_avg[:, 3], 97.5)), 4))

    # 2D boot draws + single seed (std -> NaN) + unrounded output
    agg_single = eval_utils.aggregate_seed_and_boot_metrics(pts[:1], db_avg, round_digits=None)
    assert np.isnan(agg_single["acc_std"])
    assert agg_single["acc_mean"] == pytest.approx(40.0)
    assert agg_single["wf1_date_ci_lo"] == pytest.approx(float(np.percentile(db_avg[:, 2], 2.5)))

    with pytest.raises(ValueError, match="pts"):
        eval_utils.aggregate_seed_and_boot_metrics(np.ones((2, 3)), db_avg)
    with pytest.raises(ValueError, match="2D or 3D"):
        eval_utils.aggregate_seed_and_boot_metrics(pts, np.ones(4))


def test_engineered_features_and_sample_weights() -> None:
    df = pd.DataFrame({
        "Activities": [0.0, 4.0, 2.0],
        "NrServices": [0.0, 2.0, 1.0],
        "NrIntReceivers": [3.0, 1.0, 0.0],
        "TotalIntentFilters": [0.0, 5.0, 2.0],
        "total_perm": [0.0, 10.0, 4.0],
        "nr_custom": [0.0, 3.0, 1.0],
        "ACCEPT_HANDOVER": [0, 1, 0],
        "WRITE_VOICEMAIL": [1, 0, 1],
    })
    base_cols = data_prep.NUMERIC_MAPPED_COLS + ["ACCEPT_HANDOVER", "WRITE_VOICEMAIL"]
    df_orig = df.copy()

    df_eng, eng_cols = data_prep.add_engineered_features(df, base_cols, include_log1p=False)
    pd.testing.assert_frame_equal(df, df_orig)  # non-mutating
    assert eng_cols == base_cols + data_prep.ENGINEERED_RATIO_COLS
    assert np.all(np.isfinite(df_eng[eng_cols].to_numpy(dtype=np.float64)))
    assert df_eng.loc[0, "perm_per_activity"] == 0.0
    assert df_eng.loc[0, "custom_perm_ratio"] == 0.0
    assert df_eng.loc[0, "intents_per_component"] == 0.0
    assert df_eng.loc[0, "service_activity_ratio"] == 0.0
    assert df_eng.loc[0, "receiver_intent_ratio"] == pytest.approx(3.0)
    assert df_eng.loc[1, "perm_per_activity"] == pytest.approx(2.5)

    df_log, log_cols = data_prep.add_engineered_features(df, base_cols, include_log1p=True)
    expected_log = [f"log1p_{c}" for c in data_prep.NUMERIC_MAPPED_COLS]
    assert log_cols == base_cols + data_prep.ENGINEERED_RATIO_COLS + expected_log
    assert np.all(np.isfinite(df_log[log_cols].to_numpy(dtype=np.float64)))
    assert df_log.loc[0, "log1p_Activities"] == 0.0
    assert df_log.loc[1, "log1p_total_perm"] == pytest.approx(np.log1p(10.0))

    # Inverse duplicate weights: vec vs vec_label, mean == 1.0
    X_base = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [2.0, 1.0],
        [2.0, 1.0],
        [3.0, 0.0],
    ], dtype=np.float32)
    y_lbl = np.array([0, 0, 1, 1, 1, 2])

    w_vec = data_prep.compute_inverse_duplicate_weights(X_base, mode="vec", power=1.0)
    assert w_vec.mean() == pytest.approx(1.0)
    # Counts are [3, 3, 3, 2, 2, 1] -> raw [1/3, 1/3, 1/3, 1/2, 1/2, 1] -> sum=3, mean=0.5 -> normalized [2/3, 2/3, 2/3, 1, 1, 2]
    np.testing.assert_allclose(w_vec, [2 / 3, 2 / 3, 2 / 3, 1.0, 1.0, 2.0], atol=1e-12)

    w_vl = data_prep.compute_inverse_duplicate_weights(X_base, y=y_lbl, mode="vec_label", power=1.0)
    assert w_vl.mean() == pytest.approx(1.0)
    # (vec, y) counts are [2, 2, 1, 2, 2, 1] -> raw [0.5, 0.5, 1.0, 0.5, 0.5, 1.0] -> mean=2/3
    np.testing.assert_allclose(w_vl, [0.75, 0.75, 1.5, 0.75, 0.75, 1.5], atol=1e-12)

    w_p05 = data_prep.compute_inverse_duplicate_weights(X_base, mode="vec", power=0.5)
    assert w_p05.mean() == pytest.approx(1.0)
    assert data_prep.compute_inverse_duplicate_weights(np.empty((0, 2), dtype=np.float32)).size == 0

    with pytest.raises(ValueError, match="Unsupported mode"):
        data_prep.compute_inverse_duplicate_weights(X_base, mode="invalid")
    with pytest.raises(ValueError, match="y must be provided"):
        data_prep.compute_inverse_duplicate_weights(X_base, mode="vec_label")

    # Temporal recency weights: min_weight floor and mean == 1.0
    yrs = np.array([2008, 2010, 2014, 2016, 2017])
    w_rec = data_prep.compute_temporal_recency_weights(yrs, cutoff_year=2016, half_life=2.0, min_weight=0.10)
    assert w_rec.mean() == pytest.approx(1.0)
    # At 2008 (age=8, 2^-4 = 0.0625 < 0.10) -> floored to 0.10; at 2010 (age=6, 2^-3 = 0.125 > 0.10)
    assert w_rec[0] / w_rec[3] == pytest.approx(0.10)
    assert w_rec[1] / w_rec[3] == pytest.approx(0.125)
    assert w_rec[2] / w_rec[3] == pytest.approx(0.5)
    assert w_rec[4] == pytest.approx(w_rec[3])  # years > cutoff clamp to age=0
    assert data_prep.compute_temporal_recency_weights([]).size == 0

    with pytest.raises(ValueError, match="half_life"):
        data_prep.compute_temporal_recency_weights(yrs, half_life=0.0)

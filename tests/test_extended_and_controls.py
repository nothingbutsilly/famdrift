"""Unit and smoke tests for date-grouped controls, RFECV caching, extended models, figures, and CSV schemas."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier as _SkExtraTreesClassifier
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    ablations_and_date_controls,
    benchmark,
    data_prep,
    extended_models,
    make_figures,
)


def _reference_solve_date_grouped_partition(
    M: np.ndarray,
    target: np.ndarray,
    seed: int,
    n_iters: int = 80000,
) -> np.ndarray:
    """Original dense O(C) reference implementation of solve_date_grouped_partition."""
    rng = np.random.default_rng(seed)
    M_arr = np.asarray(M, dtype=np.int64)
    tgt_arr = np.asarray(target, dtype=np.int64)
    n_dates, _ = M_arr.shape
    zero_fams = tgt_arr == 0
    pos_fams = tgt_arr > 0
    elig_idx = np.flatnonzero(~M_arr[:, zero_fams].any(axis=1))
    n_elig = len(elig_idx)
    elig_rows = int(M_arr[elig_idx].sum())
    p_init = min(0.8, max(0.05, float(tgt_arr.sum()) / max(1, elig_rows)))
    in_test = np.zeros(n_dates, dtype=bool)
    in_test[elig_idx] = rng.random(n_elig) < p_init

    tgt = tgt_arr[pos_fams]
    cur = M_arr[in_test][:, pos_fams].sum(axis=0).astype(np.int64)

    def _loss(c: np.ndarray) -> float:
        return float(np.abs(c - tgt).sum() + 50 * (c == 0).sum())

    cur_loss = _loss(cur)
    best_in = in_test.copy()
    best_loss = cur_loss

    for step in range(n_iters):
        temp = max(0.05, 3.0 * (1.0 - step / n_iters))
        if rng.random() < 0.7 or not in_test[elig_idx].any() or in_test[elig_idx].all():
            d = elig_idx[int(rng.integers(n_elig))]
            sign = -1 if in_test[d] else 1
            cand = cur + sign * M_arr[d, pos_fams]
            cand_loss = _loss(cand)
            diff = cand_loss - cur_loss
            if diff <= 0 or rng.random() < np.exp(-diff / temp):
                in_test[d] = not in_test[d]
                cur = cand
                cur_loss = cand_loss
                if cur_loss < best_loss:
                    best_loss = cur_loss
                    best_in = in_test.copy()
        else:
            te_elig = elig_idx[in_test[elig_idx]]
            tr_elig = elig_idx[~in_test[elig_idx]]
            d_out = te_elig[int(rng.integers(len(te_elig)))]
            d_in = tr_elig[int(rng.integers(len(tr_elig)))]
            cand = cur - M_arr[d_out, pos_fams] + M_arr[d_in, pos_fams]
            cand_loss = _loss(cand)
            diff = cand_loss - cur_loss
            if diff <= 0 or rng.random() < np.exp(-diff / temp):
                in_test[d_out] = False
                in_test[d_in] = True
                cur = cand
                cur_loss = cand_loss
                if cur_loss < best_loss:
                    best_loss = cur_loss
                    best_in = in_test.copy()

    in_test = best_in.copy()
    cur = M_arr[in_test][:, pos_fams].sum(axis=0).astype(np.int64)
    cur_loss = _loss(cur)
    improved = True
    while improved:
        improved = False
        for d in rng.permutation(elig_idx):
            sign = -1 if in_test[d] else 1
            cand = cur + sign * M_arr[d, pos_fams]
            cand_loss = _loss(cand)
            if cand_loss < cur_loss:
                in_test[d] = not in_test[d]
                cur = cand
                cur_loss = cand_loss
                improved = True
    return in_test


@pytest.mark.parametrize("matrix_seed", [101, 202, 303])
@pytest.mark.parametrize("solver_seed", [42, 47])
def test_solve_date_grouped_partition_dense_equivalence(matrix_seed: int, solver_seed: int) -> None:
    rng = np.random.default_rng(matrix_seed)
    n_dates, n_fams = 40, 12

    # Construct matrices with heavy shared-family swap collisions and frequent cur==0 transitions.
    M = rng.poisson(lam=1.8, size=(n_dates, n_fams)).astype(np.int64)
    # Force some zero-target families on early dates and sparse singletons on positive families
    M[:, :2] = 0
    M[:5, 0] = 3
    M[5:9, 1] = 2

    target = np.zeros(n_fams, dtype=np.int64)
    elig_mask = ~((M[:, :2] > 0).any(axis=1))
    elig_rows = np.flatnonzero(elig_mask)
    chosen = rng.choice(elig_rows, size=max(3, len(elig_rows) // 3), replace=False)
    target[2:] = M[chosen, 2:].sum(axis=0)
    # Keep at least one positive family with small count so cur==0 50-pt transitions trigger often
    target[2] = max(1, int(M[elig_rows, 2].min() + 1))

    fast = ablations_and_date_controls.solve_date_grouped_partition(M, target, seed=solver_seed, n_iters=1500)
    ref = _reference_solve_date_grouped_partition(M, target, seed=solver_seed, n_iters=1500)
    np.testing.assert_array_equal(fast, ref)
    assert not M[fast, :2].any()  # zero-target families excluded from test dates


def test_rfecv_disk_cache_miss_hit_restoration_and_key_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_results = tmp_path / "results"
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_results)

    rng = np.random.default_rng(42)
    X = rng.normal(size=(72, 10)).astype(np.float32)
    y = np.tile(np.arange(3, dtype=np.int64), 24)
    est_cfg = {"type": "rf", "n_estimators": 8, "n_jobs": 1}

    # 1. Cold miss creates cache entry
    res_miss = benchmark.fit_rfecv_only(
        X, y, seed=42, step=2, cv=3, estimator_cfg=est_cfg, scoring="accuracy", use_cache=True, deterministic=True
    )
    cache_dir = tmp_results / "cache"
    cache_files = list(cache_dir.glob("rfecv_*.npz"))
    assert len(cache_files) == 1

    # 2. Warm hit restores support_, n_features_, cv_results_, transform(), and extract_curve_df without calling RFECV
    def _fail_rfecv(*args, **kwargs):
        raise AssertionError("RFECV should not be instantiated on cache hit")

    with monkeypatch.context() as m:
        m.setattr(benchmark, "RFECV", _fail_rfecv)
        res_hit = benchmark.fit_rfecv_only(
            X, y, seed=42, step=2, cv=3, estimator_cfg=est_cfg, scoring="accuracy", use_cache=True, deterministic=True
        )

    assert isinstance(res_hit, benchmark.CachedRFECVResult)
    np.testing.assert_array_equal(res_hit.support_, res_miss.support_)
    assert res_hit.n_features_ == res_miss.n_features_
    np.testing.assert_array_equal(res_hit.transform(X), res_miss.transform(X))
    for k in ("n_features", "mean_test_score", "std_test_score"):
        np.testing.assert_allclose(res_hit.cv_results_[k], res_miss.cv_results_[k], atol=1e-12)
    pd.testing.assert_frame_equal(
        benchmark.extract_curve_df(res_hit, "SYNTH"),
        benchmark.extract_curve_df(res_miss, "SYNTH"),
    )

    # 3. Distinct cache keys for (X, y, dtype, step, cv, scoring, seed)
    X_mod = X.copy()
    X_mod[0, 0] += 1.0
    y_mod = y.copy()
    y_mod[0], y_mod[1] = y_mod[1], y_mod[0]
    explicit_cv = [(np.arange(0, 48), np.arange(48, 72)), (np.arange(24, 72), np.arange(0, 24))]

    variants = [
        dict(X_tr=X_mod, y_tr=y, seed=42, step=2, cv=3, scoring="accuracy"),
        dict(X_tr=X, y_tr=y_mod, seed=42, step=2, cv=3, scoring="accuracy"),
        dict(X_tr=X.astype(np.float64), y_tr=y, seed=42, step=2, cv=3, scoring="accuracy"),
        dict(X_tr=X, y_tr=y, seed=42, step=3, cv=3, scoring="accuracy"),
        dict(X_tr=X, y_tr=y, seed=42, step=2, cv=2, scoring="accuracy"),
        dict(X_tr=X, y_tr=y, seed=42, step=2, cv=explicit_cv, scoring="accuracy"),
        dict(X_tr=X, y_tr=y, seed=42, step=2, cv=3, scoring="f1_macro"),
        dict(X_tr=X, y_tr=y, seed=43, step=2, cv=3, scoring="accuracy"),
    ]
    for v in variants:
        benchmark.fit_rfecv_only(**v, estimator_cfg=est_cfg, use_cache=True, deterministic=True)

    assert len(list(cache_dir.glob("rfecv_*.npz"))) == 1 + len(variants)

    # 4. use_cache=False bypasses cache
    monkeypatch.setenv("FAMDRIFT_CACHE_RFECV", "0")
    res_nocache = benchmark.fit_rfecv_only(
        X, y, seed=99, step=5, cv=2, estimator_cfg=est_cfg, scoring="accuracy"
    )
    assert not isinstance(res_nocache, benchmark.CachedRFECVResult)
    assert len(list(cache_dir.glob("rfecv_*.npz"))) == 1 + len(variants)


def test_remap_fold_labels_and_xgb_proba_padding() -> None:
    rng = np.random.default_rng(17)
    n_classes = 5
    # Training fold omits classes 1 and 3
    y_tr = np.tile(np.array([0, 2, 4], dtype=np.int64), 10)
    X_tr = rng.normal(size=(len(y_tr), 6)).astype(np.float32) + y_tr[:, None]
    y_val = np.array([0, 1, 2, 3, 4, 2, 0], dtype=np.int64)
    X_val = rng.normal(size=(len(y_val), 6)).astype(np.float32)

    y_tr_map, y_val_map, trained_cls = extended_models.remap_fold_labels(y_tr, y_val)
    np.testing.assert_array_equal(trained_cls, [0, 2, 4])
    np.testing.assert_array_equal(np.unique(y_tr_map), [0, 1, 2])
    np.testing.assert_array_equal(y_val_map, [0, -1, 1, -1, 2, 1, 0])

    clf = xgb.XGBClassifier(
        n_estimators=5, max_depth=2, tree_method="hist", eval_metric="mlogloss", random_state=42, n_jobs=1
    )
    clf.fit(X_tr, y_tr_map)
    raw_probs = clf.predict_proba(X_val)
    assert raw_probs.shape == (len(y_val), 3)

    padded = extended_models.pad_proba_to_full_classes(raw_probs, trained_cls[clf.classes_], n_classes)
    assert padded.shape == (len(y_val), n_classes)
    np.testing.assert_allclose(padded[:, [1, 3]], 0.0)
    np.testing.assert_allclose(padded.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(padded[:, [0, 2, 4]], raw_probs, atol=1e-12)

    with pytest.raises(ValueError, match="trained_classes length"):
        extended_models.pad_proba_to_full_classes(raw_probs, [0, 2], n_classes)


def test_temperature_scaling_and_calibration_metrics() -> None:
    # Overconfident probabilities on a 6-class problem where val only observes classes {0, 2, 5}
    logits = np.array([
        [6.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 6.0, 0.0, 0.0, 2.5],
        [2.5, 0.0, 0.0, 0.0, 0.0, 6.0],
        [5.5, 0.0, 3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 6.0],  # wrong top-1 (true=2)
    ], dtype=np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    probs_val = np.exp(logits)
    probs_val /= probs_val.sum(axis=1, keepdims=True)
    y_val = np.array([0, 2, 5, 0, 2], dtype=np.int64)

    t_opt = extended_models.fit_temperature_scaling(probs_val, y_val)
    assert np.isfinite(t_opt) and t_opt > 0.0

    probs_t1 = extended_models.apply_temperature_scaling(probs_val, 1.0)
    np.testing.assert_allclose(probs_t1, probs_val, atol=1e-9)

    probs_cal = extended_models.apply_temperature_scaling(probs_val, t_opt)
    assert probs_cal.shape == probs_val.shape
    np.testing.assert_allclose(probs_cal.sum(axis=1), 1.0, atol=1e-12)

    m_raw = extended_models.calibration_metrics(probs_val, y_val, n_bins=10)
    m_cal = extended_models.calibration_metrics(probs_cal, y_val, n_bins=10)
    assert m_cal["nll"] <= m_raw["nll"] + 1e-9
    assert 0.0 <= m_cal["ece"] <= 1.0
    assert 0.0 <= m_cal["brier"] <= 2.0

    assert extended_models.fit_temperature_scaling(np.empty((0, 4)), []) == 1.0
    empty_m = extended_models.calibration_metrics(np.empty((0, 4)), [])
    assert all(np.isnan(v) for v in empty_m.values())

    with pytest.raises(ValueError, match="temp must be finite"):
        extended_models.apply_temperature_scaling(probs_val, 0.0)


def test_risk_coverage_aurc_topk_and_aut_edge_cases() -> None:
    # Includes exact confidence ties (rows 0 & 1 at 0.90; rows 2 & 3 at 0.70) and 1-class high-conf subset.
    probs = np.array([
        [0.90, 0.05, 0.03, 0.02],  # pred=0, true=0 (correct, conf=0.90, colliding)
        [0.90, 0.06, 0.02, 0.02],  # pred=0, true=1 (wrong,   conf=0.90, unseen)
        [0.05, 0.70, 0.15, 0.10],  # pred=1, true=1 (correct, conf=0.70, colliding)
        [0.10, 0.70, 0.15, 0.05],  # pred=1, true=1 (correct, conf=0.70, unseen)
        [0.10, 0.20, 0.50, 0.20],  # pred=2, true=3 (wrong,   conf=0.50, unseen)
    ], dtype=np.float64)
    y_true = np.array([0, 1, 1, 1, 3], dtype=np.int64)
    is_coll = np.array([True, False, True, False, False], dtype=bool)

    rc = extended_models.compute_risk_coverage_and_aurc(
        probs,
        y_true,
        is_colliding_mask=is_coll,
        taus=(0.0, 0.85, 0.99),
        coverages=(1.0, 0.4, 0.0),
    )
    assert 0.0 <= rc["aurc"] <= 1.0
    assert np.isfinite(rc["e_aurc"])

    # Order invariance under confidence-tie permutation
    perm = np.array([1, 0, 3, 2, 4])
    rc_perm = extended_models.compute_risk_coverage_and_aurc(
        probs[perm],
        y_true[perm],
        is_colliding_mask=is_coll[perm],
        taus=(0.0, 0.85, 0.99),
        coverages=(1.0, 0.4, 0.0),
    )
    assert rc["aurc"] == pytest.approx(rc_perm["aurc"], abs=1e-12)
    assert rc["e_aurc"] == pytest.approx(rc_perm["e_aurc"], abs=1e-12)

    # tau=0.0 -> all 5 retained (3/5 correct = 60%); colliding=2/2 (100%), unseen=1/3 (33.33%)
    row_t0 = rc["tau_rows"][0]
    assert row_t0["n_retained"] == 5
    assert row_t0["retained_acc"] == pytest.approx(60.0)
    assert row_t0["n_colliding_retained"] == 2
    assert row_t0["n_unseen_retained"] == 3
    assert row_t0["colliding_acc"] == pytest.approx(100.0)
    assert row_t0["unseen_acc"] == pytest.approx(100.0 / 3.0)

    # tau=0.99 -> 0 retained -> NaN without errors
    row_t99 = rc["tau_rows"][2]
    assert row_t99["n_retained"] == 0 and row_t99["coverage"] == 0.0
    assert np.isnan(row_t99["retained_acc"]) and np.isnan(row_t99["retained_mf1_present"])

    # Single-class retained subset: only rows 2 & 3 have y_true == 1 if we test on y_true_1cls
    probs_1c = np.array([
        [0.95, 0.05],
        [0.95, 0.05],
        [0.55, 0.45],
    ])
    rc_1c = extended_models.compute_risk_coverage_and_aurc(
        probs_1c, np.array([0, 0, 1]), taus=(0.80,), coverages=(0.5,)
    )
    assert rc_1c["tau_rows"][0]["n_retained"] == 2
    assert rc_1c["tau_rows"][0]["retained_mf1_present"] == pytest.approx(100.0)
    assert rc["coverage_rows"][2]["n_retained"] == 0

    # Top-k + train-prior baseline
    y_train = np.array([1, 1, 1, 0, 0, 2], dtype=np.int64)  # prior rank: [1, 0, 2, 3]
    tk = extended_models.compute_topk_accuracy(probs, y_true, ks=(1, 2, 3), y_train=y_train)
    assert tk["top1"] == pytest.approx(60.0)
    assert tk["top2"] == pytest.approx(80.0)  # row 1 true=1 is 2nd highest
    assert tk["top3"] == pytest.approx(100.0)  # row 4 true=3 tied at 0.20 (ranks 2/3)
    assert tk["prior_top1"] == pytest.approx(60.0)  # class 1 appears 3/5
    assert tk["prior_top2"] == pytest.approx(80.0)  # classes {1, 0} appear 4/5

    tk_vec = extended_models.compute_topk_accuracy(
        probs, y_true, ks=(1, 2), train_prior=np.array([0.3, 0.5, 0.15, 0.05])
    )
    assert tk_vec["prior_top1"] == pytest.approx(60.0)
    assert tk_vec["prior_top2"] == pytest.approx(80.0)

    # AUT: equal_span vs sample_weighted
    vals = [60.0, 40.0, 20.0]
    cnts = [100, 300, 600]
    assert extended_models.compute_aut(vals, weighting="equal_span") == pytest.approx(40.0)
    assert extended_models.compute_aut(vals, cnts, weighting="sample_weighted") == pytest.approx(30.0)
    assert extended_models.compute_aut([55.0], [10], weighting="sample_weighted") == pytest.approx(55.0)

    with pytest.raises(ValueError, match="window_counts"):
        extended_models.compute_aut(vals, weighting="sample_weighted")


def test_tiny_synthetic_extended_benchmark_and_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(2026)
    base_cols = list(data_prep.NUMERIC_MAPPED_COLS) + [f"PERM_{i}" for i in range(6)]
    fams = ["SMSreg", "Malap", "FamA", "FamB", "FamC"]
    year_dates = [
        (2012, "1/10/2012"),
        (2013, "2/10/2013"),
        (2014, "3/10/2014"),
        (2015, "4/10/2015"),
        (2016, "5/10/2016"),
        (2017, "6/10/2017"),
        (2018, "6/15/2018"),
        (2018, "7/10/2018"),
        (2019, "8/10/2019"),
    ]
    rows = []
    for yr, dt in year_dates:
        for f_idx, fam in enumerate(fams):
            for _ in range(3):
                rec = {
                    "MalFamily": fam,
                    "_h_year": yr,
                    "_h_str": dt,
                    "_h_window": "2019-2020" if yr >= 2019 else str(yr),
                    "_h_date": pd.Timestamp(dt),
                }
                for col in data_prep.NUMERIC_MAPPED_COLS:
                    rec[col] = float(rng.integers(1, 20) + f_idx)
                for col in base_cols[len(data_prep.NUMERIC_MAPPED_COLS):]:
                    rec[col] = float(rng.integers(0, 2))
                rows.append(rec)
    df_syn = pd.DataFrame(rows)

    # Keep smoke test <2s by capping estimator counts and bootstrap draws in this synthetic test.
    class _FastET(_SkExtraTreesClassifier):
        def __init__(self, n_estimators=5, **kwargs):
            super().__init__(n_estimators=min(int(n_estimators), 5), **kwargs)

    monkeypatch.setattr(extended_models, "ExtraTreesClassifier", _FastET)
    monkeypatch.setattr(
        extended_models,
        "tune_temporal_hyperparams",
        lambda *args, **kwargs: {
            "RF500_tuned": {"n_estimators": 5, "max_depth": 10, "min_samples_leaf": 1, "max_features": "sqrt"},
            "LightGBM_tuned": {"n_estimators": 5, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 2},
            "XGBoost_tuned": {"n_estimators": 5, "learning_rate": 0.1, "max_depth": 3, "min_child_weight": 1},
        },
    )
    orig_boot_fn = extended_models.build_date_cluster_boot_weights
    orig_shared_fn = extended_models.build_shared_date_cluster_mult
    monkeypatch.setattr(
        extended_models,
        "build_date_cluster_boot_weights",
        lambda dates, seed, n_boot=25: orig_boot_fn(dates, seed, n_boot=25),
    )
    monkeypatch.setattr(
        extended_models,
        "build_shared_date_cluster_mult",
        lambda dates, seed, n_boot=25: orig_shared_fn(dates, seed, n_boot=25),
    )
    monkeypatch.setattr(
        extended_models,
        "fit_rfecv_only",
        lambda X_tr, y_tr, seed, **kw: benchmark.fit_rfecv_only(
            X_tr,
            y_tr,
            seed=seed,
            step=kw.get("step", 4),
            cv=kw.get("cv", 2),
            estimator_cfg={"type": "rf", "n_estimators": 5, "n_jobs": 1},
            scoring=kw.get("scoring", "accuracy"),
            use_cache=False,
            deterministic=True,
        ),
    )

    tables_dir = tmp_path / "tables"
    figs_dir = tmp_path / "figs"
    metrics_df, rej_aut_df = extended_models.run_extended_benchmark_on_frame(
        df_syn,
        base_cols,
        sorted(fams),
        use_cache=False,
        deterministic=True,
        seeds=[42],
        n_jobs=1,
        rfecv_step=4,
        write_outputs=True,
        tables_dir=tables_dir,
    )

    assert (tables_dir / "extended_metrics_summary.csv").exists()
    assert (tables_dir / "extended_rejection_aut.csv").exists()
    assert set(metrics_df["regime"]) == {
        "temporal_le2016",
        "random_70_30",
        "dedup_temporal_le2016",
        "non_generic_63",
    }
    assert set(rej_aut_df["record_type"]) == {"calibration", "rejection", "topk", "aut"}

    make_figures.apply_style()
    assert make_figures.run_extended_figures(tables_dir=tables_dir, out_dir=figs_dir, require=True)
    for png_name in ("extended_model_comparison.png", "extended_calibration_rejection_aut.png"):
        png_path = figs_dir / png_name
        assert png_path.exists()
        assert 0 < png_path.stat().st_size < 300 * 1024


def test_baseline_csv_schema_regression() -> None:
    tables_dir = REPO_ROOT / "results" / "tables"
    expected_schemas: dict[str, list[str]] = {
        "metrics_summary.csv": [
            "regime", "window", "model", "n_rows", "n_present_fams", "n_unique_dates",
            "acc_mean", "acc_std", "acc_date_ci_lo", "acc_date_ci_hi",
            "kappa_mean", "kappa_std", "kappa_date_ci_lo", "kappa_date_ci_hi",
            "wf1_mean", "wf1_std", "wf1_date_ci_lo", "wf1_date_ci_hi",
            "mf1_present_mean", "mf1_present_std", "mf1_present_date_ci_lo", "mf1_present_date_ci_hi",
            "test_maj_acc", "test_maj_date_ci_lo", "test_maj_date_ci_hi",
            "train_maj_acc", "train_maj_date_ci_lo", "train_maj_date_ci_hi",
        ],
        "family_matched_control_summary.csv": [
            "arm", "scope", "n_train", "n_test", "n_present_fams",
            "n_unique_dates_mean", "n_features_mean",
            "acc_mean", "acc_std", "acc_date_ci_lo", "acc_date_ci_hi",
            "kappa_mean", "kappa_std", "kappa_date_ci_lo", "kappa_date_ci_hi",
            "wf1_mean", "wf1_std", "wf1_date_ci_lo", "wf1_date_ci_hi",
            "mf1_present_mean", "mf1_present_std", "mf1_present_date_ci_lo", "mf1_present_date_ci_hi",
            "seen_pct_mean", "acc_seen_mean", "acc_unseen_mean",
        ],
        "date_grouped_control_summary.csv": [
            "arm", "scope", "n_train_mean", "n_test_mean", "n_present_fams_mean",
            "n_unique_dates_mean", "pct_dates_gt2016_mean", "n_features_mean",
            "acc_mean", "acc_std", "acc_date_ci_lo", "acc_date_ci_hi",
            "kappa_mean", "kappa_std", "kappa_date_ci_lo", "kappa_date_ci_hi",
            "wf1_mean", "wf1_std", "wf1_date_ci_lo", "wf1_date_ci_hi",
            "mf1_present_mean", "mf1_present_std", "mf1_present_date_ci_lo", "mf1_present_date_ci_hi",
            "seen_pct_mean", "acc_seen_mean", "acc_unseen_mean",
        ],
        "june15_2018_scenarios.csv": [
            "scenario", "model", "n_rows", "n_present_fams", "n_unique_dates",
            "acc_mean", "acc_std", "acc_date_ci_lo", "acc_date_ci_hi",
            "kappa_mean", "kappa_std", "kappa_date_ci_lo", "kappa_date_ci_hi",
            "mf1_present_mean", "mf1_present_std", "mf1_present_date_ci_lo", "mf1_present_date_ci_hi",
        ],
        "feb29_2008_sensitivity.csv": [
            "regime", "window", "model", "n_rows", "n_present_fams", "n_unique_dates",
            "acc_mean", "acc_std", "acc_date_ci_lo", "acc_date_ci_hi",
            "kappa_mean", "kappa_std", "kappa_date_ci_lo", "kappa_date_ci_hi",
            "mf1_present_mean", "mf1_present_std", "mf1_present_date_ci_lo", "mf1_present_date_ci_hi",
            "test_maj_acc", "train_maj_acc",
        ],
    }
    expected_counts = {
        "metrics_summary.csv": 28,
        "family_matched_control_summary.csv": 26,
        "date_grouped_control_summary.csv": 27,
        "june15_2018_scenarios.csv": 17,
        "feb29_2008_sensitivity.csv": 20,
    }
    for fname, exp_cols in expected_schemas.items():
        path = tables_dir / fname
        assert path.exists(), f"Missing committed baseline CSV: {path}"
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        assert len(cols) == expected_counts[fname], f"{fname}: expected {expected_counts[fname]} cols, got {len(cols)}"
        assert cols == exp_cols

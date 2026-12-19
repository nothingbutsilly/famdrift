"""Fast unit, parity, cache, CLI, and synthetic E2E tests for the fast-track pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from src import (  # noqa: E402
    ablations_and_date_controls,
    benchmark,
    data_prep,
    extended_models,
    family_matched_controls,
    fast_models,
    feb29_sensitivity,
    make_figures,
)
from tests.synthetic_fixtures import make_synthetic_kronodroid_frame  # noqa: E402


class _StopAfterParse(RuntimeError):
    """Sentinel raised to stop control-script main() right after CLI parsing."""


def _make_duplicate_heavy_xy(seed: int = 42, n_rows: int = 400, n_classes: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_proto = 35
    protos = np.column_stack([
        rng.integers(0, 12, size=(n_proto, 4)).astype(np.float32),
        rng.integers(0, 2, size=(n_proto, 20)).astype(np.float32),
    ])
    proto_labels = np.arange(n_proto, dtype=np.int64) % n_classes
    idx = rng.integers(0, n_proto, size=n_rows)
    X = protos[idx].copy()
    y = proto_labels[idx].copy()
    # Inject intentional cross-family label collision on prototype 0.
    coll_mask = idx == 0
    if np.sum(coll_mask) >= 2:
        coll_pos = np.flatnonzero(coll_mask)
        y[coll_pos[0]] = (proto_labels[0] + 1) % n_classes
    return X, y


def _patch_fast_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(fast_models, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(fast_models, "CACHE_DIR", cache_dir)
    return cache_dir


# ---------------------------------------------------------------------------
# 1. collapse_exact_xy exactness
# ---------------------------------------------------------------------------

def test_collapse_exact_xy_weights_precision_and_edge_cases() -> None:
    X_base = np.array([
        [1.0, 0.0, 2.0],
        [1.0, 0.0, 2.0],
        [1.0, 0.0, 2.0],
        [1.0, 0.0, 2.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 2.0],  # cross-label collision with rows 0..3
    ], dtype=np.float32)
    y_base = np.array([0, 0, 0, 0, 1, 1, 2], dtype=np.int64)

    X_u, y_u, w_p1 = data_prep.collapse_exact_xy(X_base, y_base, weight_power=1.0, normalize_weights=False)
    assert X_u.shape == (3, 3)
    assert y_u.shape == (3,)
    assert np.isclose(w_p1.sum(), float(len(X_base)))

    # Map pair -> weight for order-independent checks.
    pair_w_p1 = {(row.tobytes(), int(lbl)): float(wt) for row, lbl, wt in zip(X_u, y_u, w_p1)}
    assert pair_w_p1[(X_base[0].tobytes(), 0)] == 4.0
    assert pair_w_p1[(X_base[4].tobytes(), 1)] == 2.0
    assert pair_w_p1[(X_base[6].tobytes(), 2)] == 1.0

    # weight_power=0.5 matches raw compute_inverse_duplicate_weights(..., mode="vec_label", power=0.5)
    # summed per (vec, y) pair (up to mean normalization).
    raw_inv_w = data_prep.compute_inverse_duplicate_weights(X_base, y_base, mode="vec_label", power=0.5)
    raw_pair_agg: dict[tuple[bytes, int], float] = {}
    for row, lbl, wt in zip(X_base, y_base, raw_inv_w):
        k = (row.tobytes(), int(lbl))
        raw_pair_agg[k] = raw_pair_agg.get(k, 0.0) + float(wt)
    raw_mean = float(np.mean(list(raw_pair_agg.values())))
    raw_pair_norm = {k: v / raw_mean for k, v in raw_pair_agg.items()}

    X_u05, y_u05, w_p05_norm = data_prep.collapse_exact_xy(
        X_base, y_base, weight_power=0.5, normalize_weights=True,
    )
    assert np.isclose(w_p05_norm.mean(), 1.0, rtol=1e-12, atol=1e-12)
    pair_w_p05 = {(row.tobytes(), int(lbl)): float(wt) for row, lbl, wt in zip(X_u05, y_u05, w_p05_norm)}
    assert set(pair_w_p05.keys()) == set(raw_pair_norm.keys())
    for k in raw_pair_norm:
        assert np.isclose(pair_w_p05[k], raw_pair_norm[k], rtol=1e-12, atol=1e-12)

    # Raw int64 y precision beyond 2**24 (float32 would merge 2**25 and 2**25 + 1).
    big_y0 = np.int64(2**25)
    big_y1 = np.int64(2**25 + 1)
    assert np.float32(big_y0) == np.float32(big_y1)
    X_big = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], dtype=np.float32)
    y_big = np.array([big_y0, big_y1, big_y0], dtype=np.int64)
    _, y_big_u, w_big = data_prep.collapse_exact_xy(X_big, y_big, weight_power=1.0)
    big_map = {int(lbl): float(wt) for lbl, wt in zip(y_big_u, w_big)}
    assert big_map == {int(big_y0): 2.0, int(big_y1): 1.0}

    # Empty and 0-column safety.
    Xe, ye, we = data_prep.collapse_exact_xy(np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.int64))
    assert Xe.shape == (0, 4) and ye.shape == (0,) and we.shape == (0,)

    X0 = np.empty((4, 0), dtype=np.float32)
    y0 = np.array([1, 1, 2, 1], dtype=np.int64)
    X0_u, y0_u, w0 = data_prep.collapse_exact_xy(X0, y0, weight_power=1.0)
    assert X0_u.shape == (2, 0)
    assert {int(lbl): float(wt) for lbl, wt in zip(y0_u, w0)} == {1: 3.0, 2: 1.0}


# ---------------------------------------------------------------------------
# 2. dedup_rows_with_inverse (NumPy 2.x 1D inverse shape guard)
# ---------------------------------------------------------------------------

def test_dedup_rows_with_inverse_1d_and_exact_reconstruction() -> None:
    X, _ = _make_duplicate_heavy_xy(seed=7, n_rows=250)
    X_u, inv = data_prep.dedup_rows_with_inverse(X)
    assert inv.ndim == 1
    assert inv.shape == (len(X),)
    assert inv.dtype == np.int64
    assert X_u.shape[0] < X.shape[0]
    assert X_u[inv].shape == X.shape
    assert np.array_equal(X_u[inv], X)

    # Empty and 0-column safety.
    Xe_u, inv_e = data_prep.dedup_rows_with_inverse(np.empty((0, 5), dtype=np.float32))
    assert Xe_u.shape == (0, 5) and inv_e.ndim == 1 and inv_e.shape == (0,)

    X0 = np.empty((5, 0), dtype=np.float32)
    X0_u, inv_0 = data_prep.dedup_rows_with_inverse(X0)
    assert X0_u.shape == (1, 0) and inv_0.ndim == 1 and inv_0.shape == (5,)
    assert np.array_equal(X0_u[inv_0], X0)


# ---------------------------------------------------------------------------
# 3. fit_transform_tfidf_permissions safety & train-only IDF invariance
# ---------------------------------------------------------------------------

def test_fit_transform_tfidf_permissions_edge_cases_and_leak_freedom() -> None:
    X_tr = np.array([
        [-3.0, 0.0, 0.0, 0.0, 0.0],  # negative numeric + zero-perm row
        [0.0, 5.0, 1.0, 1.0, 0.0],
        [2.0, 1.0, 0.0, 1.0, 0.0],   # col 4 unseen in train
    ], dtype=np.float32)
    X_te_a = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0],   # all-zero row
        [-1.0, 3.0, 0.0, 0.0, 1.0],  # unseen train perm active in test
    ], dtype=np.float32)
    X_te_empty = np.empty((0, 5), dtype=np.float32)

    tr_out, [te_a_out, te_e_out] = data_prep.fit_transform_tfidf_permissions(
        X_tr, [X_te_a, X_te_empty], n_numeric=2,
    )
    assert tr_out.shape == X_tr.shape and tr_out.dtype == np.float32
    assert te_a_out.shape == X_te_a.shape and te_a_out.dtype == np.float32
    assert te_e_out.shape == (0, 5) and te_e_out.dtype == np.float32
    assert np.all(np.isfinite(tr_out))
    assert np.all(np.isfinite(te_a_out))
    # Negative numeric col clamped to 0 before log1p.
    assert tr_out[0, 0] == 0.0
    assert te_a_out[1, 0] == 0.0
    # Zero-permission rows remain all-zero in permission slice.
    assert np.all(tr_out[0, 2:] == 0.0)
    assert np.all(te_a_out[0, 2:] == 0.0)

    # Train-only IDF invariance: changing eval batch must not alter train or other eval outputs.
    X_te_shifted = np.ones((20, 5), dtype=np.float32)
    tr_out2, [te_a_out2, _] = data_prep.fit_transform_tfidf_permissions(
        X_tr, [X_te_a, X_te_shifted], n_numeric=2,
    )
    assert np.array_equal(tr_out, tr_out2)
    assert np.array_equal(te_a_out, te_a_out2)


# ---------------------------------------------------------------------------
# 4. ExtraTreesClassifier exact weighted equivalence
# ---------------------------------------------------------------------------

def test_extratrees_collapsed_exact_equivalence() -> None:
    X_tr, y_tr = _make_duplicate_heavy_xy(seed=42, n_rows=360, n_classes=6)
    X_te, _ = _make_duplicate_heavy_xy(seed=99, n_rows=120, n_classes=6)
    X_u, y_u, w_p1 = data_prep.collapse_exact_xy(X_tr, y_tr, weight_power=1.0, normalize_weights=False)
    assert X_u.shape[0] < X_tr.shape[0]
    assert np.isclose(w_p1.sum(), float(len(X_tr)))

    et_raw = ExtraTreesClassifier(n_estimators=40, random_state=42, n_jobs=1).fit(X_tr, y_tr)
    et_col = ExtraTreesClassifier(n_estimators=40, random_state=42, n_jobs=1).fit(X_u, y_u, sample_weight=w_p1)

    p_raw = et_raw.predict_proba(X_te)
    X_te_u, te_inv = data_prep.dedup_rows_with_inverse(X_te)
    p_col = et_col.predict_proba(X_te_u)[te_inv]

    assert np.allclose(p_raw, p_col, atol=1e-12, rtol=1e-12)
    assert np.array_equal(et_raw.predict(X_te), et_col.predict(X_te_u)[te_inv])


# ---------------------------------------------------------------------------
# 5. select_features_fast caching, methods, thresholds, key isolation
# ---------------------------------------------------------------------------

def test_select_features_fast_cache_methods_thresholds_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cache_dir = _patch_fast_cache(monkeypatch, tmp_path)
    X_tr, y_tr = _make_duplicate_heavy_xy(seed=11, n_rows=240, n_classes=4)

    # method="none" returns all-True without writing cache.
    mask_none = fast_models.select_features_fast(X_tr, y_tr, seed=42, method="none", use_cache=True)
    assert mask_none.shape == (X_tr.shape[1],) and np.all(mask_none)
    assert not cache_dir.exists() or list(cache_dir.glob("*.npz")) == []

    # mdi_et100 cache miss -> hit parity (no refit on hit).
    fit_calls = {"n": 0}
    orig_fit = ExtraTreesClassifier.fit

    def _counting_fit(self, *args, **kwargs):
        fit_calls["n"] += 1
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(ExtraTreesClassifier, "fit", _counting_fit)
    m_miss = fast_models.select_features_fast(
        X_tr, y_tr, seed=42, method="mdi_et100", threshold="median", use_cache=True, n_jobs=1,
    )
    assert fit_calls["n"] == 1
    assert m_miss.dtype == bool and m_miss.shape == (X_tr.shape[1],) and int(m_miss.sum()) >= 1
    npz_after_first = sorted(cache_dir.glob("fast_sel_*.npz"))
    assert len(npz_after_first) == 1

    m_hit = fast_models.select_features_fast(
        X_tr, y_tr, seed=42, method="mdi_et100", threshold="median", use_cache=True, n_jobs=1,
    )
    assert fit_calls["n"] == 1
    assert np.array_equal(m_miss, m_hit)

    # Threshold options & >=1 feature guarantee.
    m_mean = fast_models.select_features_fast(
        X_tr, y_tr, seed=42, method="mdi_et100", threshold="mean", use_cache=True, n_jobs=1,
    )
    m_q75 = fast_models.select_features_fast(
        X_tr, y_tr, seed=42, method="mdi_et100", threshold="q75", use_cache=True, n_jobs=1,
    )
    m_huge = fast_models.select_features_fast(
        X_tr, y_tr, seed=42, method="mdi_et100", threshold=999.0, use_cache=True, n_jobs=1,
    )
    assert int(m_mean.sum()) >= 1
    assert 1 <= int(m_q75.sum()) <= X_tr.shape[1]
    assert int(m_huge.sum()) == 1

    # Key isolation across seed and weight_power.
    _ = fast_models.select_features_fast(
        X_tr, y_tr, seed=43, method="mdi_et100", threshold="median", use_cache=True, n_jobs=1,
    )
    _ = fast_models.select_features_fast(
        X_tr, y_tr, seed=42, method="mdi_et100", threshold="median", weight_power=1.0, use_cache=True, n_jobs=1,
    )
    assert len(list(cache_dir.glob("fast_sel_*.npz"))) == 6

    # rfecv_u runs and returns >=1 feature.
    m_rfecv = fast_models.select_features_fast(
        X_tr, y_tr, seed=42, method="rfecv_u", use_cache=True, n_jobs=1,
    )
    assert m_rfecv.dtype == bool and m_rfecv.shape == (X_tr.shape[1],) and int(m_rfecv.sum()) >= 1


# ---------------------------------------------------------------------------
# 6. Synthetic E2E run_fast_benchmark + make_figures.run_fast_figures + blend/backoff
# ---------------------------------------------------------------------------

def test_synthetic_e2e_fast_benchmark_and_figures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_fast_cache(monkeypatch, tmp_path)
    out_tables = tmp_path / "tables"
    out_figs = tmp_path / "figs"

    metrics_df, timing_df, comp_df = fast_models.run_fast_benchmark(
        dataset="synthetic",
        seeds=[42],
        selector="mdi_et100",
        include_gbdt=False,
        use_cache=True,
        n_jobs=1,
        write_outputs=True,
        tables_dir=out_tables,
        include_timing=True,
    )
    ms_path = out_tables / "fast_metrics_summary.csv"
    tm_path = out_tables / "fast_timing_log.csv"
    cp_path = out_tables / "fast_vs_baseline_comparison.csv"
    assert ms_path.exists() and not metrics_df.empty
    assert tm_path.exists() and not timing_df.empty
    assert cp_path.exists() and isinstance(comp_df, pd.DataFrame)
    assert fast_models.BLEND_MODEL_NAME in set(metrics_df["model"])
    assert fast_models.XGB_MODEL_NAME not in set(metrics_df["model"])

    ok = make_figures.run_fast_figures(tables_dir=out_tables, out_dir=out_figs, require=True)
    assert ok is True
    fig_path = out_figs / "fast_speed_vs_accuracy.png"
    assert fig_path.exists()
    assert 0 < fig_path.stat().st_size < 300 * 1024

    # Validate FastDriftBlend probabilities and predict_with_exact_backoff directly.
    df_syn, feats, fams = make_synthetic_kronodroid_frame(seed=42, n_rows=600, n_families=8, n_perms=40)
    fam_to_idx = {f: i for i, f in enumerate(fams)}
    tr_df = df_syn[df_syn["_h_year"] <= 2016]
    te_df = df_syn[df_syn["_h_year"] > 2016].iloc[:120]
    X_tr = tr_df[feats].to_numpy(dtype=np.float32)
    y_tr = np.array([fam_to_idx[f] for f in tr_df["MalFamily"]], dtype=np.int64)
    X_te = te_df[feats].to_numpy(dtype=np.float32)

    probs_by_model, _ = fast_models._fit_predict_fast_suite_for_seed(
        X_tr, y_tr, X_te, n_classes=len(fams), seed=42,
        selector="mdi_et100", include_gbdt=False, use_cache=True, n_jobs=1,
    )
    blend_p = probs_by_model[fast_models.BLEND_MODEL_NAME]
    assert blend_p.shape == (len(X_te), len(fams))
    assert np.all(np.isfinite(blend_p))
    assert np.all(blend_p >= 0.0)
    assert np.allclose(blend_p.sum(axis=1), 1.0, atol=1e-10)

    # predict_with_exact_backoff: seen row blends with alpha; unseen row unchanged.
    X_probe_te = np.vstack([X_tr[:1], np.full((1, X_tr.shape[1]), 999.0, dtype=np.float32)])
    p_unseen = np.full((2, len(fams)), 1.0 / len(fams), dtype=np.float64)
    p_back = fast_models.predict_with_exact_backoff(
        p_unseen, X_tr, y_tr, X_probe_te, n_classes=len(fams), alpha=0.6,
    )
    assert np.allclose(p_back.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(p_back[1], p_unseen[1], atol=1e-12)
    assert not np.allclose(p_back[0], p_unseen[0], atol=1e-6)


# ---------------------------------------------------------------------------
# 7. extended_models.load_or_tune_temporal_hyperparams cache round-trip
# ---------------------------------------------------------------------------

def test_extended_models_tuning_cache_round_trip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    X_tr, y_tr = _make_duplicate_heavy_xy(seed=5, n_rows=60, n_classes=4)
    years_tr = np.array([2013 + (i % 4) for i in range(len(X_tr))], dtype=np.int64)
    calls: list[bool] = []

    def _fake_tuner(X, y, yrs, n_classes, seed, n_jobs, fast=False):
        calls.append(bool(fast))
        return {"RF_tuned": {"n_estimators": 50 if fast else 500, "call_idx": len(calls)}}

    monkeypatch.setattr(extended_models, "tune_temporal_hyperparams", _fake_tuner)

    # Miss -> writes JSON cache.
    r1 = extended_models.load_or_tune_temporal_hyperparams(
        X_tr, y_tr, years_tr, n_classes=4, seed=42, use_cache=True, fast=False, cache_dir=tmp_path,
    )
    assert calls == [False]
    assert len(list(tmp_path.glob("tuned_params_*.json"))) == 1

    # Hit -> returns cached dict without re-running tuner.
    r2 = extended_models.load_or_tune_temporal_hyperparams(
        X_tr, y_tr, years_tr, n_classes=4, seed=42, use_cache=True, fast=False, cache_dir=tmp_path,
    )
    assert r2 == r1
    assert calls == [False]

    # fast=True uses a separate cache key.
    r3 = extended_models.load_or_tune_temporal_hyperparams(
        X_tr, y_tr, years_tr, n_classes=4, seed=42, use_cache=True, fast=True, cache_dir=tmp_path,
    )
    assert calls == [False, True]
    assert r3["RF_tuned"]["n_estimators"] == 50
    assert len(list(tmp_path.glob("tuned_params_*.json"))) == 2

    # use_cache=False bypasses existing cache entry.
    r4 = extended_models.load_or_tune_temporal_hyperparams(
        X_tr, y_tr, years_tr, n_classes=4, seed=42, use_cache=False, fast=False, cache_dir=tmp_path,
    )
    assert calls == [False, True, False]
    assert r4["RF_tuned"]["call_idx"] == 3


# ---------------------------------------------------------------------------
# 8. --fast CLI flags across all modified scripts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("mod", "argv", "expected_fast", "expected_lgb", "expected_prefix"),
    [
        (family_matched_controls, ["--fast"], True, None, "fast_"),
        (family_matched_controls, ["--fast", "--output-prefix", "custom_"], True, None, "custom_"),
        (family_matched_controls, [], False, None, ""),
        (feb29_sensitivity, ["--fast"], True, None, "fast_"),
        (feb29_sensitivity, [], False, None, ""),
        (ablations_and_date_controls, ["--fast"], True, False, "fast_"),
        (ablations_and_date_controls, ["--fast", "--include-lgb"], True, True, "fast_"),
        (ablations_and_date_controls, ["--fast", "--output-prefix", "p_"], True, False, "p_"),
    ],
)
def test_control_scripts_fast_cli_flags(
    monkeypatch: pytest.MonkeyPatch,
    mod: object,
    argv: list[str],
    expected_fast: bool,
    expected_lgb: bool | None,
    expected_prefix: str,
) -> None:
    captured: dict[str, object] = {}
    orig_parse_args = argparse.ArgumentParser.parse_args

    def _capture_parse(self, args=None, namespace=None):
        ns = orig_parse_args(self, args=args, namespace=namespace)
        captured["ns"] = ns
        raise _StopAfterParse

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture_parse)
    with pytest.raises(_StopAfterParse):
        mod.main(argv)  # type: ignore[attr-defined]

    ns = captured["ns"]
    assert ns.fast is expected_fast  # type: ignore[attr-defined]
    if expected_lgb is not None:
        assert ns.include_lgb is expected_lgb  # type: ignore[attr-defined]
    resolved_prefix = ns.output_prefix if ns.output_prefix is not None else ("fast_" if ns.fast else "")  # type: ignore[attr-defined]
    assert resolved_prefix == expected_prefix


def test_benchmark_and_extended_fast_cli_flags() -> None:
    b_args = benchmark.parse_args(["--mode", "fast", "--selector", "rfecv_u", "--no-gbdt", "--dataset", "synthetic"])
    assert b_args.mode == "fast"
    assert b_args.selector == "rfecv_u"
    assert b_args.no_gbdt is True
    assert b_args.dataset == "synthetic"

    b_default = benchmark.parse_args([])
    assert b_default.mode == "baseline"
    assert b_default.selector == "mdi_et100"
    assert b_default.no_gbdt is False
    assert b_default.dataset == "kronodroid"

    e_args = extended_models.parse_args(["--fast", "--seeds", "42"])
    assert e_args.fast is True
    assert [int(s) for s in e_args.seeds] == [42]

    e_default = extended_models.parse_args([])
    assert e_default.fast is False

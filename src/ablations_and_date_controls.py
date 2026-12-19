"""Ablation and control experiments:
1. All-172 (no RFECV) ET18 vs ET500 on POOLED_2017_2020 (seeds 42-51, with date-clustered CIs).
2. Date-grouped shuffle control (full & dedup, seeds 42-51) assigning whole HighestModDate
   clusters to train or test to match per-family chronological (n_train, n_test), plus
   four-step dedup matched-35 ladder.
3. 6/15/2018 three-scenario decomposition across all 5 models (seeds 42-51):
   (A) all rows, 38 families; (B) 32 non-exclusive families keeping 6/15/2018; (C) 32 families
   with 6/15/2018 removed.

Outputs (prefixed with --output-prefix, default "" or "fast_" under --fast):
  results/tables/et18_vs_et500.csv
  results/tables/june15_2018_scenarios.csv
  results/tables/date_grouped_control_runs.csv
  results/tables/date_grouped_control_summary.csv
  results/tables/date_grouped_control_targets.csv
  results/tables/dedup_decomposition_ladder.csv

Usage:
    python src/ablations_and_date_controls.py [--fast] [--include-lgb] [--output-prefix PREFIX]
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, insort
from collections.abc import Sequence
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

try:
    from benchmark import (
        CUTOFF_YEAR,
        SEEDS,
        TABLES_DIR,
        fit_rfecv_only,
        make_models,
    )
    from data_prep import (
        apply_cutoff_filter,
        collapse_exact_xy,
        dedup_rows_with_inverse,
        load_clean_base,
        make_dedup_dataset,
    )
    from eval_utils import (
        BOOT_SEED,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        point_metrics,
        seen_unseen_decomposition,
    )
except ImportError:  # pragma: no cover
    from src.benchmark import (
        CUTOFF_YEAR,
        SEEDS,
        TABLES_DIR,
        fit_rfecv_only,
        make_models,
    )
    from src.data_prep import (
        apply_cutoff_filter,
        collapse_exact_xy,
        dedup_rows_with_inverse,
        load_clean_base,
        make_dedup_dataset,
    )
    from src.eval_utils import (
        BOOT_SEED,
        aggregate_seed_and_boot_metrics,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        point_metrics,
        seen_unseen_decomposition,
    )


def _select_features(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    fast: bool,
) -> tuple[np.ndarray, int]:
    """Return (boolean_mask, n_selected_features) via fast MDI or baseline RFECV."""
    if fast:
        try:
            from fast_models import select_features_fast
        except ImportError:  # pragma: no cover
            from src.fast_models import select_features_fast

        sel = np.asarray(
            select_features_fast(X_tr, y_tr, seed=seed, method="mdi_et100", use_cache=True),
            dtype=bool,
        )
        return sel, int(sel.sum())

    rfecv = fit_rfecv_only(X_tr, y_tr, seed)
    return rfecv.support_, int(rfecv.n_features_)


def _make_fast_scenario_models(seed: int, include_lgb: bool = False) -> list[tuple[str, object, bool]]:
    """Return (name, estimator, use_collapsed_fit) tuples for fast June 15 scenario runs."""
    import xgboost as xgb

    models: list[tuple[str, object, bool]] = [
        ("ET500", ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=-1), True),
        ("ET18", ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1), True),
        ("RF100", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1), True),
        (
            "XGB_u_exact_b64",
            xgb.XGBClassifier(
                n_estimators=100,
                max_bin=64,
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
                eval_metric="mlogloss",
            ),
            True,
        ),
    ]
    if include_lgb:
        import lightgbm as lgb

        models.append((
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
            False,
        ))
    return models


def solve_date_grouped_partition(
    M: np.ndarray,
    target: np.ndarray,
    seed: int,
    n_iters: int = 80000,
) -> np.ndarray:
    """Assign whole date clusters (rows of M) to test (True) or train (False).

    Restricts candidate test dates to those with zero rows from target==0 families
    so test receives the exact target family set, then optimizes L1 count error from
    a randomized seed initialization via simulated annealing + greedy polish.
    """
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

    pos_idx = np.flatnonzero(pos_fams)
    tgt_pos = tgt_arr[pos_idx].tolist()
    cur_pos = M_arr[in_test][:, pos_idx].sum(axis=0).astype(np.int64).tolist()

    # Precompute sparse (pos_fam_index, count) pairs for each eligible date cluster.
    M_elig_pos = M_arr[:, pos_idx]
    elig_list = elig_idx.tolist()
    sparse_rows: dict[int, list[tuple[int, int]]] = {}
    for d in elig_list:
        row = M_elig_pos[d]
        nz = np.flatnonzero(row)
        sparse_rows[d] = [(int(j), int(row[j])) for j in nz]

    in_test_list = in_test.tolist()
    te_list = [d for d in elig_list if in_test_list[d]]
    tr_list = [d for d in elig_list if not in_test_list[d]]
    n_in_test_elig = len(te_list)

    cur_loss = float(sum(abs(c - t) + (50 if c == 0 else 0) for c, t in zip(cur_pos, tgt_pos)))
    best_in = in_test_list.copy()
    best_loss = cur_loss

    def _delta_only(d: int, sign: int) -> int:
        dl = 0
        for j, cnt in sparse_rows[d]:
            old_v = cur_pos[j]
            new_v = old_v + sign * cnt
            t = tgt_pos[j]
            dl += abs(new_v - t) - abs(old_v - t)
            if new_v == 0:
                dl += 50
            if old_v == 0:
                dl -= 50
        return dl

    def _apply_and_delta(d: int, sign: int) -> int:
        dl = 0
        for j, cnt in sparse_rows[d]:
            old_v = cur_pos[j]
            new_v = old_v + sign * cnt
            t = tgt_pos[j]
            dl += abs(new_v - t) - abs(old_v - t)
            if new_v == 0:
                dl += 50
            if old_v == 0:
                dl -= 50
            cur_pos[j] = new_v
        return dl

    for step in range(n_iters):
        temp = max(0.05, 3.0 * (1.0 - step / n_iters))
        if rng.random() < 0.7 or n_in_test_elig == 0 or n_in_test_elig == n_elig:
            d = elig_list[int(rng.integers(n_elig))]
            sign = -1 if in_test_list[d] else 1
            diff = float(_delta_only(d, sign))
            if diff <= 0 or rng.random() < np.exp(-diff / temp):
                for j, cnt in sparse_rows[d]:
                    cur_pos[j] += sign * cnt
                if sign < 0:
                    in_test_list[d] = False
                    te_list.pop(bisect_left(te_list, d))
                    insort(tr_list, d)
                    n_in_test_elig -= 1
                else:
                    in_test_list[d] = True
                    tr_list.pop(bisect_left(tr_list, d))
                    insort(te_list, d)
                    n_in_test_elig += 1
                cur_loss += diff
                if cur_loss < best_loss:
                    best_loss = cur_loss
                    best_in = in_test_list.copy()
        else:
            d_out = te_list[int(rng.integers(len(te_list)))]
            d_in = tr_list[int(rng.integers(len(tr_list)))]
            # Apply -M[d_out] then +M[d_in] sequentially so shared nonzero families
            # preserve exact cur==0 50-pt transitions and abs() sign flips.
            dl_out = _apply_and_delta(d_out, -1)
            dl_in = _apply_and_delta(d_in, 1)
            diff = float(dl_out + dl_in)
            if diff <= 0 or rng.random() < np.exp(-diff / temp):
                in_test_list[d_out] = False
                in_test_list[d_in] = True
                te_list.pop(bisect_left(te_list, d_out))
                insort(te_list, d_in)
                tr_list.pop(bisect_left(tr_list, d_in))
                insort(tr_list, d_out)
                cur_loss += diff
                if cur_loss < best_loss:
                    best_loss = cur_loss
                    best_in = in_test_list.copy()
            else:
                for j, cnt in sparse_rows[d_in]:
                    cur_pos[j] -= cnt
                for j, cnt in sparse_rows[d_out]:
                    cur_pos[j] += cnt

    in_test_list = best_in.copy()
    in_test = np.array(in_test_list, dtype=bool)
    cur_pos = M_elig_pos[in_test].sum(axis=0).astype(np.int64).tolist()
    cur_loss = float(sum(abs(c - t) + (50 if c == 0 else 0) for c, t in zip(cur_pos, tgt_pos)))
    improved = True
    while improved:
        improved = False
        for d_np in rng.permutation(elig_idx):
            d = int(d_np)
            sign = -1 if in_test_list[d] else 1
            dl = _delta_only(d, sign)
            if dl < 0:
                for j, cnt in sparse_rows[d]:
                    cur_pos[j] += sign * cnt
                in_test_list[d] = not in_test_list[d]
                cur_loss += float(dl)
                improved = True
    return np.array(in_test_list, dtype=bool)


def eval_et18_vs_et500(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    te_df: pd.DataFrame,
    feats: list[str],
    fam_to_idx: dict[str, int],
    n_classes: int,
    fast: bool = False,
    output_prefix: str = "",
) -> pd.DataFrame:
    print("\n=== ALL-172 ET18 vs ET500 (SEEDS 42-51) ===", flush=True)
    X_te = te_df[feats].to_numpy(dtype=np.float32)
    y_te = np.array([fam_to_idx[f] for f in te_df["MalFamily"]], dtype=np.int32)
    pres = np.unique(y_te).astype(np.int32)
    sms_idx = fam_to_idx["SMSreg"]
    no_sms = y_te != sms_idx
    y_te_ns = y_te[no_sms]
    pres_ns = np.unique(y_te_ns).astype(np.int32)
    tr_maj = int(np.bincount(y_tr, minlength=n_classes).argmax())

    date_bw, n_dates = build_date_cluster_boot_weights(
        te_df["_h_str"].to_numpy(), BOOT_SEED + 777 + sum(ord(c) for c in "POOLED_2017_2020")
    )
    date_bw_ns, _ = build_date_cluster_boot_weights(
        te_df.loc[no_sms, "_h_str"].to_numpy(), BOOT_SEED + 777 + sum(ord(c) for c in "POOLED_2017_2020_excl_SMSreg")
    )

    if fast:
        X_tr_u, y_tr_u, w_tr = collapse_exact_xy(X_tr, y_tr, weight_power=1.0)
        X_te_u, te_inv = dedup_rows_with_inverse(X_te)

    out_rows = []
    for n_est in (18, 500):
        t0 = time.perf_counter()
        preds_all, preds_ns = {}, {}
        pts_all, pts_ns = [], []
        sms_corr, sms_pred = [], []

        for seed in SEEDS:
            et = ExtraTreesClassifier(n_estimators=n_est, random_state=seed, n_jobs=-1)
            if fast:
                et.fit(X_tr_u, y_tr_u, sample_weight=w_tr)
                yp = et.predict(X_te_u)[te_inv].astype(np.int32)
            else:
                et.fit(X_tr, y_tr)
                yp = et.predict(X_te).astype(np.int32)
            skey = str(seed)
            preds_all[skey] = yp
            preds_ns[skey] = yp[no_sms]
            pts_all.append(point_metrics(y_te, yp, n_classes, pres))
            pts_ns.append(point_metrics(y_te_ns, yp[no_sms], n_classes, pres_ns))
            sms_corr.append(int((yp[y_te == sms_idx] == sms_idx).sum()))
            sms_pred.append(int((yp == sms_idx).sum()))

        db_all, _, _ = bootstrap_from_weights(y_te, preds_all, n_classes, pres, date_bw, tr_maj)
        db_ns, _, _ = bootstrap_from_weights(y_te_ns, preds_ns, n_classes, pres_ns, date_bw_ns, tr_maj)
        agg_all = aggregate_seed_and_boot_metrics(pts_all, [db_all[str(s)] for s in SEEDS], round_digits=4)
        agg_ns = aggregate_seed_and_boot_metrics(pts_ns, [db_ns[str(s)] for s in SEEDS], round_digits=4)

        row = {
            "model": f"ET{n_est}_all172",
            "n_estimators": n_est,
            "n_test": len(y_te),
            "n_fams": int(len(pres)),
            "n_dates": n_dates,
            "acc_mean": agg_all["acc_mean"],
            "acc_std": agg_all["acc_std"],
            "acc_date_ci_lo": agg_all["acc_date_ci_lo"],
            "acc_date_ci_hi": agg_all["acc_date_ci_hi"],
            "kappa_mean": agg_all["kappa_mean"],
            "kappa_std": agg_all["kappa_std"],
            "kappa_date_ci_lo": agg_all["kappa_date_ci_lo"],
            "kappa_date_ci_hi": agg_all["kappa_date_ci_hi"],
            "mf1_mean": agg_all["mf1_present_mean"],
            "mf1_std": agg_all["mf1_present_std"],
            "mf1_date_ci_lo": agg_all["mf1_present_date_ci_lo"],
            "mf1_date_ci_hi": agg_all["mf1_present_date_ci_hi"],
            "acc_excl_smsreg_mean": agg_ns["acc_mean"],
            "acc_excl_smsreg_std": agg_ns["acc_std"],
            "acc_excl_smsreg_date_ci_lo": agg_ns["acc_date_ci_lo"],
            "acc_excl_smsreg_date_ci_hi": agg_ns["acc_date_ci_hi"],
            "sms_correct_mean": round(float(np.mean(sms_corr)), 2),
            "sms_correct_std": round(float(np.std(sms_corr, ddof=1)), 2),
            "sms_total": int((y_te == sms_idx).sum()),
            "sms_pred_total_mean": round(float(np.mean(sms_pred)), 2),
        }
        out_rows.append(row)
        print(
            f"ET{n_est}_all172 ({time.perf_counter()-t0:.1f}s): acc={row['acc_mean']:.2f}+/-{row['acc_std']:.2f} "
            f"[{row['acc_date_ci_lo']:.2f}, {row['acc_date_ci_hi']:.2f}] | excl_sms={row['acc_excl_smsreg_mean']:.2f}+/-{row['acc_excl_smsreg_std']:.2f} | "
            f"mf1={row['mf1_mean']:.2f}+/-{row['mf1_std']:.2f} | sms={row['sms_correct_mean']:.1f}+/-{row['sms_correct_std']:.1f}/{row['sms_total']}",
            flush=True,
        )
    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(TABLES_DIR / f"{output_prefix}et18_vs_et500.csv", index=False)
    return df_out


def eval_june15_scenarios(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    te_df: pd.DataFrame,
    feats: list[str],
    fam_to_idx: dict[str, int],
    n_classes: int,
    fast: bool = False,
    include_lgb: bool = False,
    output_prefix: str = "",
) -> pd.DataFrame:
    if fast:
        model_names = [m[0] for m in _make_fast_scenario_models(SEEDS[0], include_lgb=include_lgb)]
        print(
            f"\n=== 6/15/2018 THREE SCENARIOS (A, B, C) [FAST: {len(model_names)} MODELS={model_names}] (SEEDS 42-51) ===",
            flush=True,
        )
    else:
        model_names = [m[0] for m in make_models(SEEDS[0])]
        print("\n=== 6/15/2018 THREE SCENARIOS (A, B, C) ACROSS 5 MODELS (SEEDS 42-51) ===", flush=True)
    t0 = time.perf_counter()
    te_excl_615 = te_df[te_df["_h_str"] != "6/15/2018"]
    fams_32 = sorted(te_excl_615["MalFamily"].unique().tolist())
    assert len(fams_32) == 32

    scenarios = [
        ("A_all_38_fams_incl_6_15_2018", te_df),
        ("B_32_non_excl_fams_incl_6_15_2018", te_df[te_df["MalFamily"].isin(fams_32)]),
        ("C_32_non_excl_fams_excl_6_15_2018", te_excl_615),
    ]
    tr_maj = int(np.bincount(y_tr, minlength=n_classes).argmax())

    sc_X = {sn: sdf[feats].to_numpy(dtype=np.float32) for sn, sdf in scenarios}
    sc_y = {sn: np.array([fam_to_idx[f] for f in sdf["MalFamily"]], dtype=np.int32) for sn, sdf in scenarios}
    sc_dates = {sn: sdf["_h_str"].to_numpy() for sn, sdf in scenarios}
    sc_pres = {sn: np.unique(sc_y[sn]).astype(np.int32) for sn, _ in scenarios}
    preds = {sn: {m: [] for m in model_names} for sn, _ in scenarios}

    for seed in SEEDS:
        ts = time.perf_counter()
        sel, _ = _select_features(X_tr, y_tr, seed, fast=fast)
        X_tr_sel = X_tr[:, sel]
        if fast:
            X_tr_u, y_tr_u, w_tr = collapse_exact_xy(X_tr_sel, y_tr, weight_power=1.0)
            sc_dedup = {sn: dedup_rows_with_inverse(sc_X[sn][:, sel]) for sn, _ in scenarios}
            for mname, clf, use_col in _make_fast_scenario_models(seed, include_lgb=include_lgb):
                if use_col:
                    clf.fit(X_tr_u, y_tr_u, sample_weight=w_tr)
                else:
                    clf.fit(X_tr_sel, y_tr)
                for sn, _ in scenarios:
                    X_te_u, te_inv = sc_dedup[sn]
                    preds[sn][mname].append(clf.predict(X_te_u)[te_inv].astype(np.int32))
        else:
            for mname, clf in make_models(seed):
                clf.fit(X_tr_sel, y_tr)
                for sn, _ in scenarios:
                    preds[sn][mname].append(clf.predict(sc_X[sn][:, sel]).astype(np.int32))
        print(f"  scenario seed={seed} done ({time.perf_counter()-ts:.1f}s)", flush=True)

    rows = []
    for sn, _ in scenarios:
        yw = sc_y[sn]
        pres = sc_pres[sn]
        dbw, n_dates = build_date_cluster_boot_weights(sc_dates[sn], BOOT_SEED + 6150 + sum(ord(c) for c in sn))
        sn_preds = {
            f"{mname}__{s_i}": preds[sn][mname][s_i]
            for mname in model_names
            for s_i in range(len(SEEDS))
        }
        db_all, _, _ = bootstrap_from_weights(yw, sn_preds, n_classes, pres, dbw, tr_maj)
        for mname in model_names:
            pts = [point_metrics(yw, yp, n_classes, pres) for yp in preds[sn][mname]]
            boot_list = [db_all[f"{mname}__{s_i}"] for s_i in range(len(SEEDS))]
            agg = aggregate_seed_and_boot_metrics(pts, boot_list, round_digits=4)
            rows.append({
                "scenario": sn,
                "model": mname,
                "n_rows": len(yw),
                "n_present_fams": int(len(pres)),
                "n_unique_dates": n_dates,
                "acc_mean": agg["acc_mean"],
                "acc_std": agg["acc_std"],
                "acc_date_ci_lo": agg["acc_date_ci_lo"],
                "acc_date_ci_hi": agg["acc_date_ci_hi"],
                "kappa_mean": agg["kappa_mean"],
                "kappa_std": agg["kappa_std"],
                "kappa_date_ci_lo": agg["kappa_date_ci_lo"],
                "kappa_date_ci_hi": agg["kappa_date_ci_hi"],
                "mf1_present_mean": agg["mf1_present_mean"],
                "mf1_present_std": agg["mf1_present_std"],
                "mf1_present_date_ci_lo": agg["mf1_present_date_ci_lo"],
                "mf1_present_date_ci_hi": agg["mf1_present_date_ci_hi"],
            })

    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(TABLES_DIR / f"{output_prefix}june15_2018_scenarios.csv", index=False)
    print(f"6/15/2018 scenarios completed in {time.perf_counter()-t0:.1f}s")
    print(df_sc.to_string(index=False))
    return df_sc


def eval_date_grouped_controls(
    df_shared: pd.DataFrame,
    df_dedup: pd.DataFrame,
    fams_full: list[str],
    fams_dedup: list[str],
    feats: list[str],
    fast: bool = False,
    output_prefix: str = "",
) -> None:
    print("\n=== DATE-GROUPED SHUFFLE CONTROL (FULL & DEDUP, SEEDS 42-51) ===", flush=True)
    run_rows, summary_rows, tva_rows = [], [], []

    for arm_name, data, fams, boot_seed in [
        ("date_grouped_shuffled", df_shared, fams_full, BOOT_SEED + 888),
        ("dedup_date_grouped_shuffled", df_dedup, fams_dedup, BOOT_SEED + 999),
    ]:
        fam_to_idx = {f: i for i, f in enumerate(fams)}
        n_classes = len(fams)
        sms_idx = fam_to_idx["SMSreg"]
        X = data[feats].to_numpy(dtype=np.float32)
        y = np.array([fam_to_idx[f] for f in data["MalFamily"]], dtype=np.int32)

        dates = data["_h_str"].to_numpy()
        u_dates, inv = np.unique(dates, return_inverse=True)
        is_temp_test = (data["_h_year"] > CUTOFF_YEAR).to_numpy()
        target_te = np.bincount(y[is_temp_test], minlength=n_classes)
        target_tr = np.bincount(y[~is_temp_test], minlength=n_classes)

        M = np.zeros((len(u_dates), n_classes), dtype=np.int32)
        np.add.at(M, (inv, y), 1)
        is_2017plus_date = np.array([(data["_h_year"].to_numpy()[inv == d] > CUTOFF_YEAR).all() for d in range(len(u_dates))])

        shared_date_mult, shared_date_inv, _ = build_shared_date_cluster_mult(dates, boot_seed)

        pts_store = {"all": [], "excl_SMSreg": []}
        boot_store = {"all": [], "excl_SMSreg": []}
        extra_store = {
            "all": {"n_train": [], "n_test": [], "n_present_fams": [], "n_unique_dates": [], "n_features": [], "seen_pct": [], "acc_seen": [], "acc_unseen": [], "pct_dates_gt2016": []},
            "excl_SMSreg": {"n_train": [], "n_test": [], "n_present_fams": [], "n_unique_dates": [], "n_features": []},
        }
        achieved_per_seed = []

        for seed in SEEDS:
            t0 = time.perf_counter()
            in_test_dates = solve_date_grouped_partition(M, target_te, seed)
            te = in_test_dates[inv]
            tr = ~te
            te_idx = np.flatnonzero(te)
            ach_te = np.bincount(y[te], minlength=n_classes)
            achieved_per_seed.append(ach_te)

            sel, n_features = _select_features(X[tr], y[tr], seed, fast=fast)
            et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)
            if fast:
                X_tr_u, y_tr_u, w_tr = collapse_exact_xy(X[tr][:, sel], y[tr], weight_power=1.0)
                et.fit(X_tr_u, y_tr_u, sample_weight=w_tr)
                X_te_u, te_inv = dedup_rows_with_inverse(X[te][:, sel])
                pred = et.predict(X_te_u)[te_inv].astype(np.int32)
            else:
                et.fit(X[tr][:, sel], y[tr])
                pred = et.predict(X[te][:, sel]).astype(np.int32)

            yt = y[te]
            present = np.unique(yt).astype(np.int32)
            train_maj = int(np.bincount(y[tr], minlength=n_classes).argmax())
            acc, kap, wf1, mf1, _ = point_metrics(yt, pred, n_classes, present)

            no_sms = yt != sms_idx
            yt_ns, pred_ns = yt[no_sms], pred[no_sms]
            pres_ns = np.unique(yt_ns).astype(np.int32)
            acc_ns, kap_ns, wf1_ns, mf1_ns, _ = point_metrics(yt_ns, pred_ns, n_classes, pres_ns)

            dec = seen_unseen_decomposition(X[tr], X[te], yt, pred)
            seen_pct = dec["s_pct"]
            acc_seen = dec["a_s_pct"]
            acc_unseen = dec["a_u_pct"]
            n_dates = int(in_test_dates.sum())
            n_dates_ns = int(data["_h_str"].iloc[te_idx[no_sms]].nunique())
            pct_gt2016 = 100.0 * float((in_test_dates & is_2017plus_date).sum()) / max(1, n_dates)
            l1_err = int(np.abs(ach_te - target_te).sum())

            run_rows.append({
                "arm": arm_name, "seed": seed, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                "l1_count_err": l1_err, "n_present_fams": int(len(present)), "n_unique_dates": n_dates,
                "pct_dates_gt2016": round(pct_gt2016, 2), "n_features": n_features,
                "acc": round(acc, 4), "kappa": round(kap, 4), "wf1": round(wf1, 4), "mf1_present": round(mf1, 4),
                "acc_excl_smsreg": round(acc_ns, 4), "kappa_excl_smsreg": round(kap_ns, 4), "mf1_excl_smsreg": round(mf1_ns, 4),
                "seen_pct": round(seen_pct, 4),
                "acc_seen": round(acc_seen, 4) if not np.isnan(acc_seen) else np.nan,
                "acc_unseen": round(acc_unseen, 4) if not np.isnan(acc_unseen) else np.nan,
            })

            pts_store["all"].append((acc, kap, wf1, mf1))
            pts_store["excl_SMSreg"].append((acc_ns, kap_ns, wf1_ns, mf1_ns))
            extra_store["all"]["n_train"].append(int(tr.sum()))
            extra_store["all"]["n_test"].append(int(te.sum()))
            extra_store["all"]["n_present_fams"].append(int(len(present)))
            extra_store["all"]["n_unique_dates"].append(n_dates)
            extra_store["all"]["n_features"].append(n_features)
            extra_store["all"]["seen_pct"].append(seen_pct)
            extra_store["all"]["acc_seen"].append(acc_seen)
            extra_store["all"]["acc_unseen"].append(acc_unseen)
            extra_store["all"]["pct_dates_gt2016"].append(pct_gt2016)

            extra_store["excl_SMSreg"]["n_train"].append(int(tr.sum()))
            extra_store["excl_SMSreg"]["n_test"].append(int(len(yt_ns)))
            extra_store["excl_SMSreg"]["n_present_fams"].append(int(len(pres_ns)))
            extra_store["excl_SMSreg"]["n_unique_dates"].append(n_dates_ns)
            extra_store["excl_SMSreg"]["n_features"].append(n_features)

            dbw = shared_date_mult[:, shared_date_inv[te_idx]]
            dbo_all, _, _ = bootstrap_from_weights(yt, {"ET18": pred}, n_classes, present, dbw, train_maj)
            boot_store["all"].append(dbo_all["ET18"])

            dbw_ns = shared_date_mult[:, shared_date_inv[te_idx[no_sms]]]
            dbo_ns, _, _ = bootstrap_from_weights(yt_ns, {"ET18": pred_ns}, n_classes, pres_ns, dbw_ns, train_maj)
            boot_store["excl_SMSreg"].append(dbo_ns["ET18"])

            print(
                f"  {arm_name:28s} seed={seed} n_test={te.sum()} L1={l1_err} acc={acc:.2f}% "
                f"kap={kap:.2f}% mf1={mf1:.2f}% excl_sms={acc_ns:.2f}% ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

        for scope in ("all", "excl_SMSreg"):
            agg = aggregate_seed_and_boot_metrics(pts_store[scope], boot_store[scope], round_digits=4)
            ex = extra_store[scope]
            summary_rows.append({
                "arm": arm_name, "scope": scope,
                "n_train_mean": round(float(np.mean(ex["n_train"])), 1),
                "n_test_mean": round(float(np.mean(ex["n_test"])), 1),
                "n_present_fams_mean": round(float(np.mean(ex["n_present_fams"])), 1),
                "n_unique_dates_mean": round(float(np.mean(ex["n_unique_dates"])), 1),
                "pct_dates_gt2016_mean": round(float(np.mean(ex["pct_dates_gt2016"])), 2) if scope == "all" else np.nan,
                "n_features_mean": round(float(np.mean(ex["n_features"])), 2),
                "acc_mean": agg["acc_mean"],
                "acc_std": agg["acc_std"],
                "acc_date_ci_lo": agg["acc_date_ci_lo"],
                "acc_date_ci_hi": agg["acc_date_ci_hi"],
                "kappa_mean": agg["kappa_mean"],
                "kappa_std": agg["kappa_std"],
                "kappa_date_ci_lo": agg["kappa_date_ci_lo"],
                "kappa_date_ci_hi": agg["kappa_date_ci_hi"],
                "wf1_mean": agg["wf1_mean"],
                "wf1_std": agg["wf1_std"],
                "wf1_date_ci_lo": agg["wf1_date_ci_lo"],
                "wf1_date_ci_hi": agg["wf1_date_ci_hi"],
                "mf1_present_mean": agg["mf1_present_mean"],
                "mf1_present_std": agg["mf1_present_std"],
                "mf1_present_date_ci_lo": agg["mf1_present_date_ci_lo"],
                "mf1_present_date_ci_hi": agg["mf1_present_date_ci_hi"],
                "seen_pct_mean": round(float(np.mean(ex["seen_pct"])), 4) if scope == "all" else np.nan,
                "acc_seen_mean": round(float(np.nanmean(ex["acc_seen"])), 4) if scope == "all" else np.nan,
                "acc_unseen_mean": round(float(np.nanmean(ex["acc_unseen"])), 4) if scope == "all" else np.nan,
            })

        ach_arr = np.array(achieved_per_seed)
        tot_per_fam = target_tr + target_te
        for fi in np.flatnonzero(target_te > 0):
            ach_te_f = ach_arr[:, fi]
            ach_tr_f = tot_per_fam[fi] - ach_te_f
            tva_rows.append({
                "arm": arm_name, "family": fams[fi],
                "target_n_train": int(target_tr[fi]), "achieved_n_train_mean": round(float(ach_tr_f.mean()), 2),
                "target_n_test": int(target_te[fi]), "achieved_n_test_mean": round(float(ach_te_f.mean()), 2),
                "achieved_n_test_min": int(ach_te_f.min()), "achieved_n_test_max": int(ach_te_f.max()),
                "mean_test_diff": round(float(ach_te_f.mean() - target_te[fi]), 2),
            })

    pd.DataFrame(run_rows).to_csv(TABLES_DIR / f"{output_prefix}date_grouped_control_runs.csv", index=False)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(TABLES_DIR / f"{output_prefix}date_grouped_control_summary.csv", index=False)
    tva_df = pd.DataFrame(tva_rows).sort_values(["arm", "target_n_test"], ascending=[True, False])
    tva_df.to_csv(TABLES_DIR / f"{output_prefix}date_grouped_control_targets.csv", index=False)

    # Build 4-step dedup matched-35 ladder using matching metrics_summary & family_matched_control_summary tables
    ms_path = TABLES_DIR / f"{output_prefix}metrics_summary.csv"
    fc_path = TABLES_DIR / f"{output_prefix}family_matched_control_summary.csv"
    if not ms_path.exists() or not fc_path.exists():
        if fast:
            print(
                f"\nSkipping {output_prefix}dedup_decomposition_ladder.csv: prerequisite tables not found "
                f"({ms_path.name}, {fc_path.name}).",
                flush=True,
            )
            return
        raise FileNotFoundError(
            "Missing prerequisite summary tables; run src/benchmark.py and src/family_matched_controls.py first."
        )
    ms = pd.read_csv(ms_path)
    fc = pd.read_csv(fc_path)
    rand_model = "ET18"
    ms_rand = ms[(ms["regime"] == "dedup_random_70_30") & (ms["window"] == "matched_dedup_35_fams") & (ms["model"] == rand_model)]
    fc_shuf = fc[(fc["arm"] == "dedup_shuffled") & (fc["scope"] == "all")]
    fc_temp = fc[(fc["arm"] == "dedup_temporal") & (fc["scope"] == "all")]
    if fast and (ms_rand.empty or fc_shuf.empty or fc_temp.empty):
        print(
            f"\nSkipping {output_prefix}dedup_decomposition_ladder.csv: matching {rand_model}/dedup rows not found "
            f"in {ms_path.name} / {fc_path.name}.",
            flush=True,
        )
        return
    r_rand = ms_rand.iloc[0]
    r_shuf = fc_shuf.iloc[0]
    r_dg = sum_df[(sum_df["arm"] == "dedup_date_grouped_shuffled") & (sum_df["scope"] == "all")].iloc[0]
    r_temp = fc_temp.iloc[0]

    ladder = []
    for step_name, row in [
        ("1_dedup_random_matched_35", r_rand),
        ("2_dedup_row_shuffled", r_shuf),
        ("3_dedup_date_grouped_shuffled", r_dg),
        ("4_dedup_temporal", r_temp),
    ]:
        ladder.append({
            "step": step_name,
            "acc_mean": round(float(row["acc_mean"]), 4),
            "acc_date_ci_lo": round(float(row["acc_date_ci_lo"]), 4),
            "acc_date_ci_hi": round(float(row["acc_date_ci_hi"]), 4),
            "kappa_mean": round(float(row["kappa_mean"]), 4),
            "kappa_date_ci_lo": round(float(row["kappa_date_ci_lo"]), 4),
            "kappa_date_ci_hi": round(float(row["kappa_date_ci_hi"]), 4),
            "mf1_mean": round(float(row["mf1_present_mean"]), 4),
            "mf1_date_ci_lo": round(float(row["mf1_present_date_ci_lo"]), 4),
            "mf1_date_ci_hi": round(float(row["mf1_present_date_ci_hi"]), 4),
        })
    lad_df = pd.DataFrame(ladder)
    lad_df["acc_drop_from_prev_pt"] = (-lad_df["acc_mean"].diff()).round(4)
    lad_df.to_csv(TABLES_DIR / f"{output_prefix}dedup_decomposition_ladder.csv", index=False)
    print("\n4-Step Dedup Matched-35 Ladder:")
    print(lad_df.to_string(index=False))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Ablation and date-grouped control experiments."
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use fast MDI feature selection (mdi_et100, cached), collapsed (X, y) fitting, deduped prediction, and XGB_u_exact_b64 in June 15 scenarios.",
    )
    parser.add_argument(
        "--include-lgb",
        action="store_true",
        help="Include raw LightGBM in June 15 scenarios under --fast (default False under --fast; always included without --fast).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help='Prefix for output CSV filenames (defaults to "fast_" when --fast is set, "" otherwise).',
    )
    args = parser.parse_args(argv)
    fast = bool(args.fast)
    include_lgb = bool(args.include_lgb)
    out_prefix = args.output_prefix if args.output_prefix is not None else ("fast_" if fast else "")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    if fast:
        print(
            f"=== FAST MODE ENABLED: select_features_fast(method='mdi_et100', use_cache=True) + "
            f"collapse_exact_xy + dedup_rows_with_inverse + XGB_u_exact_b64 | "
            f"include_lgb={include_lgb} | output_prefix={out_prefix!r} ===",
            flush=True,
        )

    df_base, feats = load_clean_base()
    df_shared, fams_full = apply_cutoff_filter(df_base, CUTOFF_YEAR)
    df_dedup, fams_dedup, _ = make_dedup_dataset(df_shared, feats, CUTOFF_YEAR)

    fam_to_idx = {f: i for i, f in enumerate(fams_full)}
    n_classes = len(fams_full)
    tr_df = df_shared[df_shared["_h_year"] <= CUTOFF_YEAR]
    te_df = df_shared[df_shared["_h_year"] > CUTOFF_YEAR]
    X_tr = tr_df[feats].to_numpy(dtype=np.float32)
    y_tr = np.array([fam_to_idx[f] for f in tr_df["MalFamily"]], dtype=np.int32)

    eval_et18_vs_et500(X_tr, y_tr, te_df, feats, fam_to_idx, n_classes, fast=fast, output_prefix=out_prefix)
    eval_date_grouped_controls(df_shared, df_dedup, fams_full, fams_dedup, feats, fast=fast, output_prefix=out_prefix)
    eval_june15_scenarios(
        X_tr, y_tr, te_df, feats, fam_to_idx, n_classes,
        fast=fast, include_lgb=include_lgb, output_prefix=out_prefix,
    )

    print(f"\nCompleted ablations and date-grouped controls in {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()

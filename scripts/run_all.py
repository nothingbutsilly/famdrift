"""Single end-to-end reproducibility runner for the KronoDroid MAPFam-pipeline drift study.

Executes:
1. Shared filtered dataset manifest & Step 0 date-cluster audit (via step0_step1_prepare logic).
2. 5-model comparison (ET18, ET18_bal, RF100, LightGBM, XGBoost) across 3 regimes (10 seeds [42..51]):
   - Random 70/30
   - Dedup Random 70/30
   - Temporal <=2016 -> 2017, 2018, 2019-2020, 2018_excl_6_15_2018, POOLED_2017_2020,
     POOLED_2017_2020_excl_6_15_2018, POOLED_2017_2020_excl_SMSreg
   - Plus Dedup Temporal <=2016 for ET18 decomposition completeness
3. Metrics per (model, regime, window): accuracy, kappa, weighted-F1, macro-F1 over present
   families, test-majority-class oracle accuracy, train-majority-class baseline accuracy,
   10-seed SD, row-level bootstrap 95% CIs (B=1000), and HighestModDate-clustered
   bootstrap 95% CIs (B=1000) for all temporal windows.
4. Accuracy decomposition table (s, a_s, a_u, a_u term, s*(a_s - a_u) lift, random-vs-temporal gap).
5. Per-family recall & precision (>=30 test rows in 2017+) with unique-vector counts,
   per-window unique-vector counts, top-3 family shares, and dedup counts.
6. Publication-ready PNG figures (300 DPI) + RFECV Seed 42 curves + runtime log + README_results.txt.

Usage:
    .venv/Scripts/python.exe scripts/run_all.py
"""

from pathlib import Path
import time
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

from run_temporal_suite import (
    GENERIC_FAMILIES,
    apply_cutoff_filter,
    load_clean_base,
    make_dedup_dataset,
    row_bytes_keys,
)
from step0_step1_prepare import load_real_malware, run_step0_date_clusters, run_step1_filter, get_feature_columns

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
SEEDS = list(range(42, 52))
N_BOOT = 1000
BOOT_SEED = 20261212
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


def fit_rfecv_only(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> RFECV:
    rf = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    rfecv = RFECV(estimator=rf, step=5, cv=cv, scoring="accuracy", n_jobs=1)
    rfecv.fit(X_tr, y_tr)
    return rfecv


def cm_metrics(
    cm: np.ndarray,
    present_labels: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Return (acc, kappa, weighted_f1, macro_f1_present, test_majority_acc) in % from C x C CM."""
    n = float(cm.sum())
    row_sums = cm.sum(axis=1).astype(float)
    col_sums = cm.sum(axis=0).astype(float)
    tp = np.diag(cm).astype(float)

    acc = float(tp.sum() / n)
    pe = float(np.dot(row_sums, col_sums) / (n * n))
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0

    denom = 2.0 * tp + (col_sums - tp) + (row_sums - tp)
    f1_c = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    wf1 = float(np.dot(f1_c, row_sums) / n)
    mf1 = float(f1_c[present_labels].mean()) if len(present_labels) > 0 else float("nan")
    maj_acc = float(row_sums.max() / n)
    return 100.0 * acc, 100.0 * kappa, 100.0 * wf1, 100.0 * mf1, 100.0 * maj_acc


def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    present_labels: np.ndarray,
) -> tuple[float, float, float, float, float]:
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    return cm_metrics(cm, present_labels)


def build_row_boot_weights(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float64)


def build_date_cluster_boot_weights(date_strs: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    """Resample distinct HighestModDate strings with replacement and map back to row weights."""
    _, inv = np.unique(date_strs, return_inverse=True)
    n_dates = int(inv.max() + 1)
    rng = np.random.default_rng(seed)
    date_mult = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=N_BOOT).astype(np.float64)
    row_weights = date_mult[:, inv]
    return row_weights, n_dates


def build_shared_date_cluster_mult(all_date_strs: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw one shared cluster-multinomial table over all unique dates for cross-seed consistent bootstrap."""
    _, inv = np.unique(all_date_strs, return_inverse=True)
    n_dates = int(inv.max() + 1)
    rng = np.random.default_rng(seed)
    date_mult = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=N_BOOT).astype(np.float64)
    return date_mult, inv, n_dates


def bootstrap_from_weights(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    n_classes: int,
    present_labels: np.ndarray,
    boot_weights: np.ndarray,
    train_maj_cls: int = 0,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Return (model -> (B, 4) [acc, kappa, wf1, mf1], (B,) test_maj_acc, (B,) train_maj_acc)."""
    n_boot = boot_weights.shape[0]
    test_maj_arr = np.empty(n_boot, dtype=float)
    train_maj_arr = np.empty(n_boot, dtype=float)
    out = {m: np.empty((n_boot, 4), dtype=float) for m in preds_by_model}
    pairs = {m: y_true * n_classes + yp for m, yp in preds_by_model.items()}
    cc = n_classes * n_classes

    for b in range(n_boot):
        w = boot_weights[b]
        w_sum = float(w.sum())
        true_counts = np.bincount(y_true, weights=w, minlength=n_classes)
        test_maj_arr[b] = 100.0 * float(true_counts.max() / w_sum)
        train_maj_arr[b] = 100.0 * float(true_counts[train_maj_cls] / w_sum)
        for m, p_idx in pairs.items():
            cm = np.bincount(p_idx, weights=w, minlength=cc).reshape(n_classes, n_classes)
            # Recompute present families per bootstrap resample (intersected with target present_labels)
            # so omitted rare families are excluded from Macro-F1 instead of injecting 0.0.
            active_present = present_labels[cm.sum(axis=1)[present_labels] > 0]
            acc, kap, wf1, mf1, _ = cm_metrics(cm, active_present)
            out[m][b, 0] = acc
            out[m][b, 1] = kap
            out[m][b, 2] = wf1
            out[m][b, 3] = mf1
    return out, test_maj_arr, train_maj_arr


def seen_unseen_decomposition(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    tr_keys = set(row_bytes_keys(X_tr))
    te_keys = row_bytes_keys(X_te)
    is_seen = np.array([k in tr_keys for k in te_keys], dtype=bool)
    n_te = len(y_te)
    n_seen = int(is_seen.sum())
    s = n_seen / n_te
    a_s = 100.0 * float((y_te[is_seen] == y_pred[is_seen]).mean()) if n_seen > 0 else float("nan")
    a_u = 100.0 * float((y_te[~is_seen] == y_pred[~is_seen]).mean()) if n_seen < n_te else float("nan")
    acc = 100.0 * float((y_te == y_pred).mean())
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


def extract_curve_df(rfecv: RFECV, label: str) -> pd.DataFrame:
    return pd.DataFrame({
        "regime": label,
        "n_features": rfecv.cv_results_["n_features"].astype(int),
        "selected_n_features": int(rfecv.n_features_),
        "mean_cv_acc": rfecv.cv_results_["mean_test_score"].astype(float),
        "std_cv_acc": rfecv.cv_results_["std_test_score"].astype(float),
    })


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()
    log_lines: list[str] = [
        "=== RUN_ALL REPRODUCIBILITY & TIMING LOG ===",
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

    # --- STEP 1: Raw Step 0/1 manifest + Shared dataset ---
    t0 = time.perf_counter()
    df_raw = load_real_malware()
    feature_cols = get_feature_columns(df_raw)
    step0_txt = run_step0_date_clusters(df_raw, feature_cols)
    _, step1_txt, kept_families_chk, vc_train_chk = run_step1_filter(df_raw)
    (RESULTS_DIR / "step0_step1_manifest.txt").write_text(step0_txt + "\n\n" + step1_txt + "\n", encoding="utf-8")
    del df_raw
    log_lines.append(f"[Step 1] Step 0 & Step 1 filter manifest: {time.perf_counter() - t0:.2f}s")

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
    pd.DataFrame(dedup_rows).to_csv(RESULTS_DIR / "dedup_family_counts.csv", index=False)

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
    pd.DataFrame(top3_records).to_csv(RESULTS_DIR / "top3_family_share.csv", index=False)

    metrics_records: list[dict] = []
    decomp_records: list[dict] = []
    curve_dfs: list[pd.DataFrame] = []

    model_names = [m[0] for m in make_models(SEEDS[0])]

    # --- STEP 2: TEMPORAL <= 2016 ---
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
        rfecv = fit_rfecv_only(X_tr_t, y_tr_t, seed)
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
            yw = win_ytrue_t[wn]
            for mname, clf in fitted:
                yp = clf.predict(Xw_sel).astype(np.int32)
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
        row_bw = build_row_boot_weights(n_w, BOOT_SEED + sum(ord(c) for c in wn))
        date_bw, n_dates_w = build_date_cluster_boot_weights(win_dates_t[wn], BOOT_SEED + 777 + sum(ord(c) for c in wn))

        # Majority baselines (test-majority oracle & train-majority baseline)
        maj_pt = 100.0 * float(np.bincount(yw, minlength=n_classes).max() / n_w)
        tr_maj_pt = 100.0 * float((yw == train_maj_cls_t).mean())
        _, maj_row_b, tr_maj_row_b = bootstrap_from_weights(
            yw, {"ET18": win_preds_t[wn]["ET18"][0]}, n_classes, pres, row_bw, train_maj_cls=train_maj_cls_t
        )
        _, maj_date_b, tr_maj_date_b = bootstrap_from_weights(
            yw, {"ET18": win_preds_t[wn]["ET18"][0]}, n_classes, pres, date_bw, train_maj_cls=train_maj_cls_t
        )
        maj_r_lo, maj_r_hi = np.percentile(maj_row_b, [2.5, 97.5])
        maj_d_lo, maj_d_hi = np.percentile(maj_date_b, [2.5, 97.5])
        tr_maj_r_lo, tr_maj_r_hi = np.percentile(tr_maj_row_b, [2.5, 97.5])
        tr_maj_d_lo, tr_maj_d_hi = np.percentile(tr_maj_date_b, [2.5, 97.5])

        for mname in model_names:
            pts = [point_metrics(yw, yp, n_classes, pres) for yp in win_preds_t[wn][mname]]
            row_b_sum = np.zeros((N_BOOT, 4), dtype=float)
            date_b_sum = np.zeros((N_BOOT, 4), dtype=float)
            for s_i in range(len(SEEDS)):
                rb, _, _ = bootstrap_from_weights(yw, {mname: win_preds_t[wn][mname][s_i]}, n_classes, pres, row_bw, train_maj_cls_t)
                db, _, _ = bootstrap_from_weights(yw, {mname: win_preds_t[wn][mname][s_i]}, n_classes, pres, date_bw, train_maj_cls_t)
                row_b_sum += rb[mname]
                date_b_sum += db[mname]
            row_b_mean = row_b_sum / len(SEEDS)
            date_b_mean = date_b_sum / len(SEEDS)
            r_lo = np.percentile(row_b_mean, 2.5, axis=0)
            r_hi = np.percentile(row_b_mean, 97.5, axis=0)
            d_lo = np.percentile(date_b_mean, 2.5, axis=0)
            d_hi = np.percentile(date_b_mean, 97.5, axis=0)

            metrics_records.append({
                "regime": "temporal_le2016",
                "window": wn,
                "model": mname,
                "n_rows": n_w,
                "n_present_fams": int(len(pres)),
                "n_unique_dates": n_dates_w,
                "acc_mean": round(float(np.mean([p[0] for p in pts])), 4),
                "acc_std": round(float(np.std([p[0] for p in pts], ddof=1)), 4),
                "acc_row_ci_lo": round(float(r_lo[0]), 4),
                "acc_row_ci_hi": round(float(r_hi[0]), 4),
                "acc_date_ci_lo": round(float(d_lo[0]), 4),
                "acc_date_ci_hi": round(float(d_hi[0]), 4),
                "kappa_mean": round(float(np.mean([p[1] for p in pts])), 4),
                "kappa_std": round(float(np.std([p[1] for p in pts], ddof=1)), 4),
                "kappa_row_ci_lo": round(float(r_lo[1]), 4),
                "kappa_row_ci_hi": round(float(r_hi[1]), 4),
                "kappa_date_ci_lo": round(float(d_lo[1]), 4),
                "kappa_date_ci_hi": round(float(d_hi[1]), 4),
                "wf1_mean": round(float(np.mean([p[2] for p in pts])), 4),
                "wf1_std": round(float(np.std([p[2] for p in pts], ddof=1)), 4),
                "wf1_row_ci_lo": round(float(r_lo[2]), 4),
                "wf1_row_ci_hi": round(float(r_hi[2]), 4),
                "wf1_date_ci_lo": round(float(d_lo[2]), 4),
                "wf1_date_ci_hi": round(float(d_hi[2]), 4),
                "mf1_present_mean": round(float(np.mean([p[3] for p in pts])), 4),
                "mf1_present_std": round(float(np.std([p[3] for p in pts], ddof=1)), 4),
                "mf1_present_row_ci_lo": round(float(r_lo[3]), 4),
                "mf1_present_row_ci_hi": round(float(r_hi[3]), 4),
                "mf1_present_date_ci_lo": round(float(d_lo[3]), 4),
                "mf1_present_date_ci_hi": round(float(d_hi[3]), 4),
                "test_maj_acc": round(maj_pt, 4),
                "test_maj_row_ci_lo": round(float(maj_r_lo), 4),
                "test_maj_row_ci_hi": round(float(maj_r_hi), 4),
                "test_maj_date_ci_lo": round(float(maj_d_lo), 4),
                "test_maj_date_ci_hi": round(float(maj_d_hi), 4),
                "train_maj_acc": round(tr_maj_pt, 4),
                "train_maj_row_ci_lo": round(float(tr_maj_r_lo), 4),
                "train_maj_row_ci_hi": round(float(tr_maj_r_hi), 4),
                "train_maj_date_ci_lo": round(float(tr_maj_d_lo), 4),
                "train_maj_date_ci_hi": round(float(tr_maj_d_hi), 4),
            })

        # ET18 decomposition row
        dl = et18_decomp_temp[wn]
        decomp_records.append({
            "regime": "temporal_le2016",
            "window": wn,
            "n_test": int(dl[0]["n_test"]),
            "s_pct": round(float(np.mean([d["s_pct"] for d in dl])), 4),
            "a_s_pct": round(float(np.mean([d["a_s_pct"] for d in dl])), 4),
            "a_u_pct": round(float(np.mean([d["a_u_pct"] for d in dl])), 4),
            "acc_pct": round(float(np.mean([d["acc_pct"] for d in dl])), 4),
            "term_au_pct": round(float(np.mean([d["term_au_pct"] for d in dl])), 4),
            "term_seen_lift_pct": round(float(np.mean([d["term_seen_lift_pct"] for d in dl])), 4),
        })

    log_lines.append(f"[Step 2] Temporal <=2016 (10 seeds x 5 models + row & date-cluster bootstrap): {time.perf_counter() - t_step:.2f}s")
    log_lines.append("  Train accuracies (%, mean +/- std): " + " | ".join(
        f"{m}={np.mean(temp_train_accs[m]):.2f}+/-{np.std(temp_train_accs[m], ddof=1):.2f}" for m in model_names
    ))

    # --- STEP 3: RANDOM 70/30 FULL ---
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
    rand_boot_all = {m: [] for m in model_names}
    rand_date_boot_all = {m: [] for m in model_names}
    rand_boot_m38 = {m: [] for m in model_names}
    rand_date_boot_m38 = {m: [] for m in model_names}
    rand_maj_boot: list[np.ndarray] = []
    rand_maj_date_boot: list[np.ndarray] = []
    rand_train_maj_boot: list[np.ndarray] = []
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

        rfecv = fit_rfecv_only(X_tr, y_tr, seed)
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

        bw = build_row_boot_weights(len(y_te), BOOT_SEED + seed)
        dbw = rand_date_mult[:, rand_date_inv[te_idx]]
        bo, mb, tr_mb = bootstrap_from_weights(y_te, preds, n_classes, all_labels, bw, train_maj_cls_r)
        dbo, dmb, tr_dmb = bootstrap_from_weights(y_te, preds, n_classes, all_labels, dbw, train_maj_cls_r)
        bm38, _, _ = bootstrap_from_weights(y_te, preds, n_classes, matched38_labels, bw, train_maj_cls_r)
        dbm38, _, _ = bootstrap_from_weights(y_te, preds, n_classes, matched38_labels, dbw, train_maj_cls_r)
        rand_maj_boot.append(mb)
        rand_maj_date_boot.append(dmb)
        rand_train_maj_boot.append(tr_mb)
        rand_train_maj_date_boot.append(tr_dmb)
        for mname in model_names:
            rand_boot_all[mname].append(bo[mname])
            rand_date_boot_all[mname].append(dbo[mname])
            rand_boot_m38[mname].append(bm38[mname][:, 3])
            rand_date_boot_m38[mname].append(dbm38[mname][:, 3])

    maj_r_lo, maj_r_hi = np.percentile(np.mean(rand_maj_boot, axis=0), [2.5, 97.5])
    maj_rd_lo, maj_rd_hi = np.percentile(np.mean(rand_maj_date_boot, axis=0), [2.5, 97.5])
    tr_maj_r_lo, tr_maj_r_hi = np.percentile(np.mean(rand_train_maj_boot, axis=0), [2.5, 97.5])
    tr_maj_rd_lo, tr_maj_rd_hi = np.percentile(np.mean(rand_train_maj_date_boot, axis=0), [2.5, 97.5])
    rand_dates_avg = int(round(float(np.mean(rand_n_dates))))
    for mname in model_names:
        b_avg = np.mean(rand_boot_all[mname], axis=0)
        db_avg = np.mean(rand_date_boot_all[mname], axis=0)
        r_lo, r_hi = np.percentile(b_avg, 2.5, axis=0), np.percentile(b_avg, 97.5, axis=0)
        d_lo, d_hi = np.percentile(db_avg, 2.5, axis=0), np.percentile(db_avg, 97.5, axis=0)
        pts = rand_pts[mname]
        metrics_records.append({
            "regime": "random_70_30",
            "window": "all_67_families",
            "model": mname,
            "n_rows": len(y_te),
            "n_present_fams": n_classes,
            "n_unique_dates": rand_dates_avg,
            "acc_mean": round(float(np.mean([p[0] for p in pts])), 4),
            "acc_std": round(float(np.std([p[0] for p in pts], ddof=1)), 4),
            "acc_row_ci_lo": round(float(r_lo[0]), 4),
            "acc_row_ci_hi": round(float(r_hi[0]), 4),
            "acc_date_ci_lo": round(float(d_lo[0]), 4),
            "acc_date_ci_hi": round(float(d_hi[0]), 4),
            "kappa_mean": round(float(np.mean([p[1] for p in pts])), 4),
            "kappa_std": round(float(np.std([p[1] for p in pts], ddof=1)), 4),
            "kappa_row_ci_lo": round(float(r_lo[1]), 4),
            "kappa_row_ci_hi": round(float(r_hi[1]), 4),
            "kappa_date_ci_lo": round(float(d_lo[1]), 4),
            "kappa_date_ci_hi": round(float(d_hi[1]), 4),
            "wf1_mean": round(float(np.mean([p[2] for p in pts])), 4),
            "wf1_std": round(float(np.std([p[2] for p in pts], ddof=1)), 4),
            "wf1_row_ci_lo": round(float(r_lo[2]), 4),
            "wf1_row_ci_hi": round(float(r_hi[2]), 4),
            "wf1_date_ci_lo": round(float(d_lo[2]), 4),
            "wf1_date_ci_hi": round(float(d_hi[2]), 4),
            "mf1_present_mean": round(float(np.mean([p[3] for p in pts])), 4),
            "mf1_present_std": round(float(np.std([p[3] for p in pts], ddof=1)), 4),
            "mf1_present_row_ci_lo": round(float(r_lo[3]), 4),
            "mf1_present_row_ci_hi": round(float(r_hi[3]), 4),
            "mf1_present_date_ci_lo": round(float(d_lo[3]), 4),
            "mf1_present_date_ci_hi": round(float(d_hi[3]), 4),
            "test_maj_acc": round(float(np.mean(rand_maj_pts)), 4),
            "test_maj_row_ci_lo": round(float(maj_r_lo), 4),
            "test_maj_row_ci_hi": round(float(maj_r_hi), 4),
            "test_maj_date_ci_lo": round(float(maj_rd_lo), 4),
            "test_maj_date_ci_hi": round(float(maj_rd_hi), 4),
            "train_maj_acc": round(float(np.mean(rand_train_maj_pts)), 4),
            "train_maj_row_ci_lo": round(float(tr_maj_r_lo), 4),
            "train_maj_row_ci_hi": round(float(tr_maj_r_hi), 4),
            "train_maj_date_ci_lo": round(float(tr_maj_rd_lo), 4),
            "train_maj_date_ci_hi": round(float(tr_maj_rd_hi), 4),
        })
        # Also record matched-38 macro-F1 row
        bm_avg = np.mean(rand_boot_m38[mname], axis=0)
        dbm_avg = np.mean(rand_date_boot_m38[mname], axis=0)
        m_lo, m_hi = np.percentile(bm_avg, [2.5, 97.5])
        md_lo, md_hi = np.percentile(dbm_avg, [2.5, 97.5])
        metrics_records.append({
            "regime": "random_70_30",
            "window": "matched_2017_2020_38_fams",
            "model": mname,
            "n_rows": len(y_te),
            "n_present_fams": int(len(matched38_labels)),
            "n_unique_dates": rand_dates_avg,
            "acc_mean": np.nan, "acc_std": np.nan, "acc_row_ci_lo": np.nan, "acc_row_ci_hi": np.nan, "acc_date_ci_lo": np.nan, "acc_date_ci_hi": np.nan,
            "kappa_mean": np.nan, "kappa_std": np.nan, "kappa_row_ci_lo": np.nan, "kappa_row_ci_hi": np.nan, "kappa_date_ci_lo": np.nan, "kappa_date_ci_hi": np.nan,
            "wf1_mean": np.nan, "wf1_std": np.nan, "wf1_row_ci_lo": np.nan, "wf1_row_ci_hi": np.nan, "wf1_date_ci_lo": np.nan, "wf1_date_ci_hi": np.nan,
            "mf1_present_mean": round(float(np.mean(rand_matched_pts[mname])), 4),
            "mf1_present_std": round(float(np.std(rand_matched_pts[mname], ddof=1)), 4),
            "mf1_present_row_ci_lo": round(float(m_lo), 4),
            "mf1_present_row_ci_hi": round(float(m_hi), 4),
            "mf1_present_date_ci_lo": round(float(md_lo), 4),
            "mf1_present_date_ci_hi": round(float(md_hi), 4),
            "test_maj_acc": np.nan, "test_maj_row_ci_lo": np.nan, "test_maj_row_ci_hi": np.nan, "test_maj_date_ci_lo": np.nan, "test_maj_date_ci_hi": np.nan,
            "train_maj_acc": np.nan, "train_maj_row_ci_lo": np.nan, "train_maj_row_ci_hi": np.nan, "train_maj_date_ci_lo": np.nan, "train_maj_date_ci_hi": np.nan,
        })

    decomp_records.append({
        "regime": "random_70_30",
        "window": "all_67_families",
        "n_test": int(et18_decomp_rand[0]["n_test"]),
        "s_pct": round(float(np.mean([d["s_pct"] for d in et18_decomp_rand])), 4),
        "a_s_pct": round(float(np.mean([d["a_s_pct"] for d in et18_decomp_rand])), 4),
        "a_u_pct": round(float(np.mean([d["a_u_pct"] for d in et18_decomp_rand])), 4),
        "acc_pct": round(float(np.mean([d["acc_pct"] for d in et18_decomp_rand])), 4),
        "term_au_pct": round(float(np.mean([d["term_au_pct"] for d in et18_decomp_rand])), 4),
        "term_seen_lift_pct": round(float(np.mean([d["term_seen_lift_pct"] for d in et18_decomp_rand])), 4),
    })
    log_lines.append(f"[Step 3] Random 70/30 (10 seeds x 5 models + row & date-cluster bootstrap): {time.perf_counter() - t_step:.2f}s")
    log_lines.append("  Train accuracies (%, mean +/- std): " + " | ".join(
        f"{m}={np.mean(rand_train_accs[m]):.2f}+/-{np.std(rand_train_accs[m], ddof=1):.2f}" for m in model_names
    ))

    # --- STEP 4: DEDUP RANDOM 70/30 (+ Matched-35 Dedup Random + Dedup Temporal ET18) ---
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
    dr_boot = {m: [] for m in model_names}
    dr_date_boot = {m: [] for m in model_names}
    dr35_boot = {m: [] for m in model_names}
    dr35_date_boot = {m: [] for m in model_names}
    dr_maj_boot: list[np.ndarray] = []
    dr_maj_date_boot: list[np.ndarray] = []
    dr_train_maj_boot: list[np.ndarray] = []
    dr_train_maj_date_boot: list[np.ndarray] = []
    dr35_maj_boot: list[np.ndarray] = []
    dr35_maj_date_boot: list[np.ndarray] = []
    dr35_train_maj_boot: list[np.ndarray] = []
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

        rfecv = fit_rfecv_only(X_tr, y_tr, seed)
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

        bw = build_row_boot_weights(len(y_te), BOOT_SEED + 100 + seed)
        dbw = dedup_date_mult[:, dedup_date_inv[te_idx]]
        bo, mb, tr_mb = bootstrap_from_weights(y_te, preds, n_classes_dedup, all_labels_d, bw, train_maj_cls_d)
        dbo, dmb, tr_dmb = bootstrap_from_weights(y_te, preds, n_classes_dedup, all_labels_d, dbw, train_maj_cls_d)
        dr_maj_boot.append(mb)
        dr_maj_date_boot.append(dmb)
        dr_train_maj_boot.append(tr_mb)
        dr_train_maj_date_boot.append(tr_dmb)

        bw35 = build_row_boot_weights(len(y_te35), BOOT_SEED + 200 + seed)
        dbw35 = dedup_date_mult[:, dedup_date_inv[te_idx35]]
        bo35, mb35, tr_mb35 = bootstrap_from_weights(y_te35, preds35, n_classes_dedup, dedup_temp_35_labels, bw35, train_maj_cls_d)
        dbo35, dmb35, tr_dmb35 = bootstrap_from_weights(y_te35, preds35, n_classes_dedup, dedup_temp_35_labels, dbw35, train_maj_cls_d)
        dr35_maj_boot.append(mb35)
        dr35_maj_date_boot.append(dmb35)
        dr35_train_maj_boot.append(tr_mb35)
        dr35_train_maj_date_boot.append(tr_dmb35)

        for mname in model_names:
            dr_boot[mname].append(bo[mname])
            dr_date_boot[mname].append(dbo[mname])
            dr35_boot[mname].append(bo35[mname])
            dr35_date_boot[mname].append(dbo35[mname])

    maj_dr_lo, maj_dr_hi = np.percentile(np.mean(dr_maj_boot, axis=0), [2.5, 97.5])
    maj_drd_lo, maj_drd_hi = np.percentile(np.mean(dr_maj_date_boot, axis=0), [2.5, 97.5])
    tr_maj_dr_lo, tr_maj_dr_hi = np.percentile(np.mean(dr_train_maj_boot, axis=0), [2.5, 97.5])
    tr_maj_drd_lo, tr_maj_drd_hi = np.percentile(np.mean(dr_train_maj_date_boot, axis=0), [2.5, 97.5])
    dr_dates_avg = int(round(float(np.mean(dr_n_dates))))

    maj_dr35_lo, maj_dr35_hi = np.percentile(np.mean(dr35_maj_boot, axis=0), [2.5, 97.5])
    maj_dr35d_lo, maj_dr35d_hi = np.percentile(np.mean(dr35_maj_date_boot, axis=0), [2.5, 97.5])
    tr_maj_dr35_lo, tr_maj_dr35_hi = np.percentile(np.mean(dr35_train_maj_boot, axis=0), [2.5, 97.5])
    tr_maj_dr35d_lo, tr_maj_dr35d_hi = np.percentile(np.mean(dr35_train_maj_date_boot, axis=0), [2.5, 97.5])
    dr35_rows_avg = int(round(float(np.mean(dr35_n_rows))))
    dr35_dates_avg = int(round(float(np.mean(dr35_n_dates))))

    for mname in model_names:
        for wlbl, pts_src, b_src, db_src, nr_val, nf_val, nd_val, tmj_pts, tmj_r, tmj_d, trj_pts, trj_r, trj_d in [
            ("all_66_families", dr_pts[mname], dr_boot[mname], dr_date_boot[mname], len(y_te), n_classes_dedup, dr_dates_avg,
             dr_maj_pts, (maj_dr_lo, maj_dr_hi), (maj_drd_lo, maj_drd_hi), dr_train_maj_pts, (tr_maj_dr_lo, tr_maj_dr_hi), (tr_maj_drd_lo, tr_maj_drd_hi)),
            ("matched_dedup_35_fams", dr35_pts[mname], dr35_boot[mname], dr35_date_boot[mname], dr35_rows_avg, int(len(dedup_temp_35_labels)), dr35_dates_avg,
             dr35_maj_pts, (maj_dr35_lo, maj_dr35_hi), (maj_dr35d_lo, maj_dr35d_hi), dr35_train_maj_pts, (tr_maj_dr35_lo, tr_maj_dr35_hi), (tr_maj_dr35d_lo, tr_maj_dr35d_hi)),
        ]:
            b_avg = np.mean(b_src, axis=0)
            db_avg = np.mean(db_src, axis=0)
            r_lo, r_hi = np.percentile(b_avg, 2.5, axis=0), np.percentile(b_avg, 97.5, axis=0)
            d_lo, d_hi = np.percentile(db_avg, 2.5, axis=0), np.percentile(db_avg, 97.5, axis=0)
            metrics_records.append({
                "regime": "dedup_random_70_30",
                "window": wlbl,
                "model": mname,
                "n_rows": nr_val,
                "n_present_fams": nf_val,
                "n_unique_dates": nd_val,
                "acc_mean": round(float(np.mean([p[0] for p in pts_src])), 4),
                "acc_std": round(float(np.std([p[0] for p in pts_src], ddof=1)), 4),
                "acc_row_ci_lo": round(float(r_lo[0]), 4),
                "acc_row_ci_hi": round(float(r_hi[0]), 4),
                "acc_date_ci_lo": round(float(d_lo[0]), 4),
                "acc_date_ci_hi": round(float(d_hi[0]), 4),
                "kappa_mean": round(float(np.mean([p[1] for p in pts_src])), 4),
                "kappa_std": round(float(np.std([p[1] for p in pts_src], ddof=1)), 4),
                "kappa_row_ci_lo": round(float(r_lo[1]), 4),
                "kappa_row_ci_hi": round(float(r_hi[1]), 4),
                "kappa_date_ci_lo": round(float(d_lo[1]), 4),
                "kappa_date_ci_hi": round(float(d_hi[1]), 4),
                "wf1_mean": round(float(np.mean([p[2] for p in pts_src])), 4),
                "wf1_std": round(float(np.std([p[2] for p in pts_src], ddof=1)), 4),
                "wf1_row_ci_lo": round(float(r_lo[2]), 4),
                "wf1_row_ci_hi": round(float(r_hi[2]), 4),
                "wf1_date_ci_lo": round(float(d_lo[2]), 4),
                "wf1_date_ci_hi": round(float(d_hi[2]), 4),
                "mf1_present_mean": round(float(np.mean([p[3] for p in pts_src])), 4),
                "mf1_present_std": round(float(np.std([p[3] for p in pts_src], ddof=1)), 4),
                "mf1_present_row_ci_lo": round(float(r_lo[3]), 4),
                "mf1_present_row_ci_hi": round(float(r_hi[3]), 4),
                "mf1_present_date_ci_lo": round(float(d_lo[3]), 4),
                "mf1_present_date_ci_hi": round(float(d_hi[3]), 4),
                "test_maj_acc": round(float(np.mean(tmj_pts)), 4),
                "test_maj_row_ci_lo": round(float(tmj_r[0]), 4),
                "test_maj_row_ci_hi": round(float(tmj_r[1]), 4),
                "test_maj_date_ci_lo": round(float(tmj_d[0]), 4),
                "test_maj_date_ci_hi": round(float(tmj_d[1]), 4),
                "train_maj_acc": round(float(np.mean(trj_pts)), 4),
                "train_maj_row_ci_lo": round(float(trj_r[0]), 4),
                "train_maj_row_ci_hi": round(float(trj_r[1]), 4),
                "train_maj_date_ci_lo": round(float(trj_d[0]), 4),
                "train_maj_date_ci_hi": round(float(trj_d[1]), 4),
            })

    decomp_records.append({
        "regime": "dedup_random_70_30",
        "window": "all_66_families",
        "n_test": int(et18_decomp_dedup_rand[0]["n_test"]),
        "s_pct": round(float(np.mean([d["s_pct"] for d in et18_decomp_dedup_rand])), 4),
        "a_s_pct": round(float(np.mean([d["a_s_pct"] for d in et18_decomp_dedup_rand])), 4),
        "a_u_pct": round(float(np.mean([d["a_u_pct"] for d in et18_decomp_dedup_rand])), 4),
        "acc_pct": round(float(np.mean([d["acc_pct"] for d in et18_decomp_dedup_rand])), 4),
        "term_au_pct": round(float(np.mean([d["term_au_pct"] for d in et18_decomp_dedup_rand])), 4),
        "term_seen_lift_pct": round(float(np.mean([d["term_seen_lift_pct"] for d in et18_decomp_dedup_rand])), 4),
    })
    decomp_records.append({
        "regime": "dedup_random_70_30",
        "window": "matched_dedup_35_fams",
        "n_test": int(round(float(np.mean(dr35_n_rows)))),
        "s_pct": round(float(np.mean([d["s_pct"] for d in et18_decomp_dedup_rand35])), 4),
        "a_s_pct": round(float(np.mean([d["a_s_pct"] for d in et18_decomp_dedup_rand35])), 4),
        "a_u_pct": round(float(np.mean([d["a_u_pct"] for d in et18_decomp_dedup_rand35])), 4),
        "acc_pct": round(float(np.mean([d["acc_pct"] for d in et18_decomp_dedup_rand35])), 4),
        "term_au_pct": round(float(np.mean([d["term_au_pct"] for d in et18_decomp_dedup_rand35])), 4),
        "term_seen_lift_pct": round(float(np.mean([d["term_seen_lift_pct"] for d in et18_decomp_dedup_rand35])), 4),
    })

    # Also run Dedup Temporal ET18 (10 seeds) with full metrics + date-clustered CIs
    X_tr_dd = tr_dd[feature_cols].to_numpy(dtype=np.float32)
    y_tr_dd = np.array([fam_to_idx_dedup[f] for f in tr_dd["MalFamily"]], dtype=np.int32)
    X_te_dd = te_dd[feature_cols].to_numpy(dtype=np.float32)
    y_te_dd = np.array([fam_to_idx_dedup[f] for f in te_dd["MalFamily"]], dtype=np.int32)
    train_maj_cls_dd_t = int(np.bincount(y_tr_dd, minlength=n_classes_dedup).argmax())
    dd_preds_t: list[np.ndarray] = []
    et18_decomp_dedup_temp: list[dict[str, float]] = []
    for seed in SEEDS:
        rfecv = fit_rfecv_only(X_tr_dd, y_tr_dd, seed)
        sel = rfecv.support_
        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)
        et.fit(X_tr_dd[:, sel], y_tr_dd)
        yp = et.predict(X_te_dd[:, sel]).astype(np.int32)
        dd_preds_t.append(yp)
        et18_decomp_dedup_temp.append(seen_unseen_decomposition(X_tr_dd, X_te_dd, y_te_dd, yp))

    dd_row_bw = build_row_boot_weights(len(y_te_dd), BOOT_SEED + 555)
    dd_date_bw, dd_n_dates = build_date_cluster_boot_weights(te_dd["_h_str"].to_numpy(), BOOT_SEED + 666)
    dd_pts = [point_metrics(y_te_dd, yp, n_classes_dedup, dedup_temp_35_labels) for yp in dd_preds_t]
    dd_rb_sum = np.zeros((N_BOOT, 4), dtype=float)
    dd_db_sum = np.zeros((N_BOOT, 4), dtype=float)
    for s_i in range(len(SEEDS)):
        rb, _, _ = bootstrap_from_weights(y_te_dd, {"ET18": dd_preds_t[s_i]}, n_classes_dedup, dedup_temp_35_labels, dd_row_bw, train_maj_cls_dd_t)
        db, _, _ = bootstrap_from_weights(y_te_dd, {"ET18": dd_preds_t[s_i]}, n_classes_dedup, dedup_temp_35_labels, dd_date_bw, train_maj_cls_dd_t)
        dd_rb_sum += rb["ET18"]
        dd_db_sum += db["ET18"]
    _, dd_maj_rb, dd_tr_maj_rb = bootstrap_from_weights(y_te_dd, {"ET18": dd_preds_t[0]}, n_classes_dedup, dedup_temp_35_labels, dd_row_bw, train_maj_cls_dd_t)
    _, dd_maj_db, dd_tr_maj_db = bootstrap_from_weights(y_te_dd, {"ET18": dd_preds_t[0]}, n_classes_dedup, dedup_temp_35_labels, dd_date_bw, train_maj_cls_dd_t)
    dd_r_lo, dd_r_hi = np.percentile(dd_rb_sum / len(SEEDS), 2.5, axis=0), np.percentile(dd_rb_sum / len(SEEDS), 97.5, axis=0)
    dd_d_lo, dd_d_hi = np.percentile(dd_db_sum / len(SEEDS), 2.5, axis=0), np.percentile(dd_db_sum / len(SEEDS), 97.5, axis=0)
    dd_maj_r_lo, dd_maj_r_hi = np.percentile(dd_maj_rb, [2.5, 97.5])
    dd_maj_d_lo, dd_maj_d_hi = np.percentile(dd_maj_db, [2.5, 97.5])
    dd_tr_maj_r_lo, dd_tr_maj_r_hi = np.percentile(dd_tr_maj_rb, [2.5, 97.5])
    dd_tr_maj_d_lo, dd_tr_maj_d_hi = np.percentile(dd_tr_maj_db, [2.5, 97.5])
    metrics_records.append({
        "regime": "dedup_temporal_le2016",
        "window": "POOLED_2017_2020",
        "model": "ET18",
        "n_rows": len(y_te_dd),
        "n_present_fams": int(len(dedup_temp_35_labels)),
        "n_unique_dates": dd_n_dates,
        "acc_mean": round(float(np.mean([p[0] for p in dd_pts])), 4),
        "acc_std": round(float(np.std([p[0] for p in dd_pts], ddof=1)), 4),
        "acc_row_ci_lo": round(float(dd_r_lo[0]), 4),
        "acc_row_ci_hi": round(float(dd_r_hi[0]), 4),
        "acc_date_ci_lo": round(float(dd_d_lo[0]), 4),
        "acc_date_ci_hi": round(float(dd_d_hi[0]), 4),
        "kappa_mean": round(float(np.mean([p[1] for p in dd_pts])), 4),
        "kappa_std": round(float(np.std([p[1] for p in dd_pts], ddof=1)), 4),
        "kappa_row_ci_lo": round(float(dd_r_lo[1]), 4),
        "kappa_row_ci_hi": round(float(dd_r_hi[1]), 4),
        "kappa_date_ci_lo": round(float(dd_d_lo[1]), 4),
        "kappa_date_ci_hi": round(float(dd_d_hi[1]), 4),
        "wf1_mean": round(float(np.mean([p[2] for p in dd_pts])), 4),
        "wf1_std": round(float(np.std([p[2] for p in dd_pts], ddof=1)), 4),
        "wf1_row_ci_lo": round(float(dd_r_lo[2]), 4),
        "wf1_row_ci_hi": round(float(dd_r_hi[2]), 4),
        "wf1_date_ci_lo": round(float(dd_d_lo[2]), 4),
        "wf1_date_ci_hi": round(float(dd_d_hi[2]), 4),
        "mf1_present_mean": round(float(np.mean([p[3] for p in dd_pts])), 4),
        "mf1_present_std": round(float(np.std([p[3] for p in dd_pts], ddof=1)), 4),
        "mf1_present_row_ci_lo": round(float(dd_r_lo[3]), 4),
        "mf1_present_row_ci_hi": round(float(dd_r_hi[3]), 4),
        "mf1_present_date_ci_lo": round(float(dd_d_lo[3]), 4),
        "mf1_present_date_ci_hi": round(float(dd_d_hi[3]), 4),
        "test_maj_acc": round(float(dd_pts[0][4]), 4),
        "test_maj_row_ci_lo": round(float(dd_maj_r_lo), 4),
        "test_maj_row_ci_hi": round(float(dd_maj_r_hi), 4),
        "test_maj_date_ci_lo": round(float(dd_maj_d_lo), 4),
        "test_maj_date_ci_hi": round(float(dd_maj_d_hi), 4),
        "train_maj_acc": round(100.0 * float((y_te_dd == train_maj_cls_dd_t).mean()), 4),
        "train_maj_row_ci_lo": round(float(dd_tr_maj_r_lo), 4),
        "train_maj_row_ci_hi": round(float(dd_tr_maj_r_hi), 4),
        "train_maj_date_ci_lo": round(float(dd_tr_maj_d_lo), 4),
        "train_maj_date_ci_hi": round(float(dd_tr_maj_d_hi), 4),
    })
    decomp_records.append({
        "regime": "dedup_temporal_le2016",
        "window": "POOLED_2017_2020",
        "n_test": int(et18_decomp_dedup_temp[0]["n_test"]),
        "s_pct": round(float(np.mean([d["s_pct"] for d in et18_decomp_dedup_temp])), 4),
        "a_s_pct": round(float(np.mean([d["a_s_pct"] for d in et18_decomp_dedup_temp])), 4),
        "a_u_pct": round(float(np.mean([d["a_u_pct"] for d in et18_decomp_dedup_temp])), 4),
        "acc_pct": round(float(np.mean([d["acc_pct"] for d in et18_decomp_dedup_temp])), 4),
        "term_au_pct": round(float(np.mean([d["term_au_pct"] for d in et18_decomp_dedup_temp])), 4),
        "term_seen_lift_pct": round(float(np.mean([d["term_seen_lift_pct"] for d in et18_decomp_dedup_temp])), 4),
    })
    log_lines.append(f"[Step 4] Dedup Random (all 66 + matched 35) + Dedup Temporal ET18: {time.perf_counter() - t_step:.2f}s")
    log_lines.append("  Train accuracies (%, mean +/- std): " + " | ".join(
        f"{m}={np.mean(dr_train_accs[m]):.2f}+/-{np.std(dr_train_accs[m], ddof=1):.2f}" for m in model_names
    ))

    # --- STEP 5: Save CSVs ---
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)

    decomp_df = pd.DataFrame(decomp_records)
    rand_row = decomp_df[decomp_df["regime"] == "random_70_30"].iloc[0]
    decomp_df["gap_vs_random_acc_pct"] = (rand_row["acc_pct"] - decomp_df["acc_pct"]).round(4)
    decomp_df["gap_from_au_pct"] = (rand_row["term_au_pct"] - decomp_df["term_au_pct"]).round(4)
    decomp_df["gap_from_seen_lift_pct"] = (rand_row["term_seen_lift_pct"] - decomp_df["term_seen_lift_pct"]).round(4)
    decomp_df.to_csv(RESULTS_DIR / "decomposition_et18.csv", index=False)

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
    pd.DataFrame(pf_records).to_csv(RESULTS_DIR / "per_family_temporal_vs_random.csv", index=False)

    # RFECV Seed 42 CSV + TXT
    curves_all = pd.concat(curve_dfs, ignore_index=True)
    curves_all.to_csv(RESULTS_DIR / "rfecv_curve_seed42.csv", index=False)
    txt_curve_lines: list[str] = []
    for reg_name, grp in curves_all.groupby("regime", sort=False):
        txt_curve_lines.append(f"=== RFECV CV-SCORE CURVE (Seed 42: {reg_name}) ===")
        txt_curve_lines.append(f"Selected n_features = {int(grp['selected_n_features'].iloc[0])}")
        txt_curve_lines.append("n_features | mean_cv_acc | std_cv_acc")
        for _, r in grp.iterrows():
            txt_curve_lines.append(f"{int(r['n_features']):10d} | {r['mean_cv_acc']:11.6f} | {r['std_cv_acc']:10.6f}")
        txt_curve_lines.append("")
    (RESULTS_DIR / "rfecv_curve_seed42.txt").write_text("\n".join(txt_curve_lines), encoding="utf-8")

    # --- STEP 6: PNG Figures ---
    t_fig = time.perf_counter()
    make_figures(metrics_df, decomp_df, curves_all)
    log_lines.append(f"[Step 5-6] CSV export & PNG figures: {time.perf_counter() - t_fig:.2f}s")
    log_lines.append(f"Total run_all elapsed: {time.perf_counter() - t_total:.2f}s")

    (RESULTS_DIR / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    write_readme_results()
    print(f"run_all.py completed in {time.perf_counter() - t_total:.1f}s")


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

    # Fig 1: Accuracy by window with row CIs (+ date-clustered CIs for temporal)
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    x = np.arange(len(win_order))
    width = 0.15
    for idx_m, m in enumerate(models_plot):
        ys, err_lo, err_hi = [], [], []
        for reg, win, _ in win_order:
            sub = metrics_df[(metrics_df["regime"] == reg) & (metrics_df["window"] == win) & (metrics_df["model"] == m)]
            r = sub.iloc[0]
            ys.append(r["acc_mean"])
            lo = r["acc_date_ci_lo"] if pd.notna(r["acc_date_ci_lo"]) else r["acc_row_ci_lo"]
            hi = r["acc_date_ci_hi"] if pd.notna(r["acc_date_ci_hi"]) else r["acc_row_ci_hi"]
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
    fig.savefig(RESULTS_DIR / "fig_accuracy_by_window.png", dpi=300)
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
            lo = r["mf1_present_date_ci_lo"] if pd.notna(r["mf1_present_date_ci_lo"]) else r["mf1_present_row_ci_lo"]
            hi = r["mf1_present_date_ci_hi"] if pd.notna(r["mf1_present_date_ci_hi"]) else r["mf1_present_row_ci_hi"]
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
    fig.savefig(RESULTS_DIR / "fig_macro_f1_by_window.png", dpi=300)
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
    fig.savefig(RESULTS_DIR / "fig_decomposition.png", dpi=300)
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
    fig.savefig(RESULTS_DIR / "fig_rfecv_curves_seed42.png", dpi=300)
    plt.close(fig)


def write_readme_results() -> None:
    txt = """# Results Inventory

Generated by `scripts/run_all.py` on the shared filtered KronoDroid `real_malware_v1.csv` dataset (67 families with >=20 samples in `HighestModDate` <= 2016; 172 mapped static features; 10 seeds `[42..51]`).

## Files
- `step0_step1_manifest.txt` — Step 0 top-6 date-cluster duplicate audit and Step 1 row-filtering cascade (`41,382` -> `38,434`).
- `kept_families.txt` — List of the 67 retained families with `<=2016` and total sample counts.
- `metrics_summary.csv` — Accuracy, Cohen's Kappa, weighted-F1, macro-F1 over present families, test-majority oracle accuracy, and train-majority baseline accuracy for all 5 models across Random 70/30, Dedup Random 70/30 (`all_66_families` and `matched_dedup_35_fams`), Dedup Temporal `ET(18)`, and Temporal (`<=2016`, including `POOLED_2017_2020_excl_SMSreg`) windows, with 10-seed SDs, row-level 95% CIs, and `HighestModDate`-clustered bootstrap 95% CIs (`B=1000`) uniformly across all regimes.
- `decomposition_et18.csv` — Exact decomposition of `ET(18)` accuracy into `a_u + s*(a_s - a_u)` and the Random-minus-Temporal gap split across unseen-vector accuracy (`a_u`) and seen-vector lift (`s*(a_s - a_u)`), including `matched_dedup_35_fams`.
- `per_family_temporal_vs_random.csv` — Per-family recall and precision (10-seed mean & std) plus unique-vector and cross-family overlap counts in Temporal (`2017–2020`) vs. Random 70/30 for the 16 families with >=30 test rows in `2017+`.
- `top3_family_share.csv` — Top-3 malware families, percentage share, unique 172-feature vectors, unique `(vector, label)` pairs, and novel pairs vs. training in each regime/window.
- `dedup_family_counts.csv` — Per-family row counts before and after collapsing identical `(172-feature vector, MalFamily)` pairs (keeping earliest `HighestModDate`).
- `rfecv_curve_seed42.csv` / `rfecv_curve_seed42.txt` — Seed 42 RFECV 3-fold CV accuracy vs. feature count for `PRIMARY_TEMPORAL_cutoff_2016` and `PRIMARY_RANDOM_cutoff_2016`.
- `fig_accuracy_by_window.png` — Bar chart of accuracy by regime/window with uniform date-clustered 95% CIs (excl. seed SD) and per-window test-majority oracle & train-majority baseline thresholds.
- `fig_macro_f1_by_window.png` — Bar chart of Macro-F1 over present families (including matched 38-family Random baseline and Pooled excl. SMSreg) with uniform date-clustered 95% CIs.
- `fig_decomposition.png` — Decomposition bar chart of `ET(18)` accuracy (`a_u`, positive seen-vector lift, and hatched crimson negative conflicting-label loss when `a_s = 0`), including `Dedup Rand (35 Fams)` vs `Dedup Temp (35 Fams)`.
- `fig_rfecv_curves_seed42.png` — Seed 42 RFECV CV-accuracy curves against 10-seed mean Random (`84.8%`) and Temporal (`28.1%`) `ET(18)` test accuracy lines.
- `run_log.txt` — Environment versions, LightGBM default collapse + train-CV fix logs, train accuracies per regime, and execution runtimes.
- `kronodroid_literature_check.txt` — Verbatim <30-word quotes and section numbers from the KronoDroid paper (`Computers & Security` 110, 2021).
- `temporal_suite_cutoff_2016.txt` / `temporal_suite_cutoff_2015.txt` — Earlier full text logs including Lookup-only baseline and `<=2015` sensitivity check.
- `random_baseline.txt` / `per_family_baseline.txt` — Earlier 5-seed random baseline text output across all 67 families.
"""
    (RESULTS_DIR / "README_results.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()

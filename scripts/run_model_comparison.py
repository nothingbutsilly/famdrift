"""Compare ET(18), class_weight='balanced' ET(18), RandomForest(100), LightGBM(100),
and XGBoost(100) across Random 70/30, Dedup Random 70/30, and Temporal (<=2016).

Uses the exact shared filtered dataset (real_malware_v1.csv, 172 mapped static
features, 67 families with >=20 samples in <=2016), identical RFECV selection per
(regime, seed), and identical 5 seeds [42, 43, 44, 45, 46].

Outputs:
- results/model_comparison_cutoff_2016.txt
- results/per_family_temporal_vs_random.txt
- results/dedup_family_counts.txt
- results/rfecv_curve_seed42.txt (re-saved with corrected TEMPORAL/RANDOM header tags)
"""

from pathlib import Path
import time
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from run_temporal_suite import (
    GENERIC_FAMILIES,
    SEEDS,
    apply_cutoff_filter,
    load_clean_base,
    make_dedup_dataset,
    save_rfecv_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
N_BOOT = 1000
BOOT_SEED = 20261212


def make_models(seed: int) -> list[tuple[str, object]]:
    return [
        ("ET18", ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)),
        ("ET18_bal", ExtraTreesClassifier(n_estimators=18, class_weight="balanced", random_state=seed, n_jobs=-1)),
        ("RF100", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)),
        ("LightGBM", lgb.LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=-1, verbose=-1)),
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
) -> tuple[float, float, float, float]:
    """Return (acc, kappa, macro_f1_present, true_majority_acc) in % from a C x C confusion matrix."""
    n = cm.sum()
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    tp = np.diag(cm)

    acc = float(tp.sum() / n)
    pe = float(np.dot(row_sums.astype(float), col_sums.astype(float)) / (float(n) * float(n)))
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0

    denom = 2 * tp + (col_sums - tp) + (row_sums - tp)
    f1_c = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    mf1 = float(f1_c[present_labels].mean()) if len(present_labels) > 0 else float("nan")
    maj_acc = float(row_sums.max() / n)
    return 100.0 * acc, 100.0 * kappa, 100.0 * mf1, 100.0 * maj_acc


def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    present_labels: np.ndarray,
) -> tuple[float, float, float, float]:
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    return cm_metrics(cm, present_labels)


def bootstrap_metrics_for_seed(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    n_classes: int,
    present_labels: np.ndarray,
    boot_weights: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute B bootstrap values for each model: shape (B, 3) for [acc, kappa, mf1] + (B,) maj_acc."""
    n_boot = boot_weights.shape[0]
    maj_arr = np.empty(n_boot, dtype=float)
    out = {m: np.empty((n_boot, 3), dtype=float) for m in preds_by_model}

    # Precompute pair indices per model
    pairs_by_model = {m: y_true * n_classes + y_pred for m, y_pred in preds_by_model.items()}
    cc = n_classes * n_classes

    for b in range(n_boot):
        w = boot_weights[b]
        # True majority depends only on y_true & w
        true_counts = np.bincount(y_true, weights=w, minlength=n_classes)
        maj_arr[b] = 100.0 * float(true_counts.max() / w.sum())
        for m, pair_idx in pairs_by_model.items():
            cm = np.bincount(pair_idx, weights=w, minlength=cc).reshape(n_classes, n_classes)
            acc, kap, mf1, _ = cm_metrics(cm, present_labels)
            out[m][b, 0] = acc
            out[m][b, 1] = kap
            out[m][b, 2] = mf1
    return out, maj_arr


def fmt_val_ci(vals: list[float], ci_lo: float, ci_hi: float) -> str:
    arr = np.array(vals, dtype=float)
    return f"{arr.mean():5.2f} +/- {arr.std(ddof=1):4.2f} [{ci_lo:5.2f}, {ci_hi:5.2f}]"


def top3_share_line(name: str, series: pd.Series) -> str:
    n = len(series)
    vc = series.value_counts().head(3)
    parts = [f"{fam}: {int(cnt)} ({100.0*int(cnt)/n:.2f}%)" for fam, cnt in vc.items()]
    return f"  {name:32s} (n={n:5d}, fams={series.nunique():2d}): " + " | ".join(parts)


def run_random_regime(
    tag: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    kept_families: list[str],
    matched_labels: np.ndarray | None = None,
    curve_lines: list[str] | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Run 5-seed random 70/30 across all 5 models. Returns (log_lines, recall_by_model[seed, fam])."""
    X = df[feature_cols].to_numpy(dtype=np.float32)
    fam_to_idx = {f: i for i, f in enumerate(kept_families)}
    y = np.array([fam_to_idx[f] for f in df["MalFamily"]], dtype=np.int32)
    n_classes = len(kept_families)
    all_labels = np.arange(n_classes, dtype=np.int32)

    model_names = [m[0] for m in make_models(SEEDS[0])]
    # Store per-seed point metrics and bootstrap distributions
    pts: dict[str, list[tuple[float, float, float]]] = {m: [] for m in model_names}
    pts_matched: dict[str, list[float]] = {m: [] for m in model_names}
    maj_pts: list[float] = []
    boot_all_seeds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    boot_matched_seeds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    maj_boot_seeds: list[np.ndarray] = []

    recalls = {m: np.zeros((len(SEEDS), n_classes), dtype=float) for m in model_names}
    n_sel_list: list[int] = []

    lines = [f"=== REGIME: {tag} (n={len(df)}, families={n_classes}) ==="]

    for s_i, seed in enumerate(SEEDS):
        t0 = time.perf_counter()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, te_idx = next(sss.split(X, y))
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        rfecv = fit_rfecv_only(X_tr, y_tr, seed)
        sel = rfecv.support_
        n_sel = int(sel.sum())
        n_sel_list.append(n_sel)
        if curve_lines is not None and seed == 42:
            save_rfecv_curve(rfecv, "PRIMARY_RANDOM_cutoff_2016", curve_lines)

        X_tr_sel, X_te_sel = X_tr[:, sel], X_te[:, sel]
        preds: dict[str, np.ndarray] = {}
        for mname, clf in make_models(seed):
            clf.fit(X_tr_sel, y_tr)
            y_pred = clf.predict(X_te_sel).astype(np.int32)
            preds[mname] = y_pred

            acc, kap, mf1, maj = point_metrics(y_te, y_pred, n_classes, all_labels)
            pts[mname].append((acc, kap, mf1))
            if mname == model_names[0]:
                maj_pts.append(maj)

            if matched_labels is not None:
                _, _, mf1_m, _ = point_metrics(y_te, y_pred, n_classes, matched_labels)
                pts_matched[mname].append(mf1_m)

            # Per-family recall
            cm_s = np.bincount(y_te * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
            tp = np.diag(cm_s)
            sup = cm_s.sum(axis=1)
            recalls[mname][s_i] = np.divide(tp, sup, out=np.zeros_like(tp, dtype=float), where=sup > 0) * 100.0

        # Bootstrap weights for this seed's test rows
        n_te = len(y_te)
        rng = np.random.default_rng(BOOT_SEED + seed)
        boot_w = rng.multinomial(n_te, np.full(n_te, 1.0 / n_te), size=N_BOOT).astype(np.float64)
        boot_out, maj_boot = bootstrap_metrics_for_seed(y_te, preds, n_classes, all_labels, boot_w)
        maj_boot_seeds.append(maj_boot)
        for mname in model_names:
            boot_all_seeds[mname].append(boot_out[mname])

        if matched_labels is not None:
            boot_m, _ = bootstrap_metrics_for_seed(y_te, preds, n_classes, matched_labels, boot_w)
            for mname in model_names:
                boot_matched_seeds[mname].append(boot_m[mname][:, 2])

        lines.append(f"  [Seed {seed}] elapsed={time.perf_counter()-t0:.1f}s | n_sel={n_sel}/172")

    # Summarize 5-seed mean +/- std and bootstrap 95% CI (averaged across the 5 splits)
    maj_boot_mean = np.mean(maj_boot_seeds, axis=0)
    maj_lo, maj_hi = np.percentile(maj_boot_mean, [2.5, 97.5])
    lines.append(f"\n  [Summary over 5 seeds | n_sel={np.mean(n_sel_list):.2f} +/- {np.std(n_sel_list, ddof=1):.2f}]")
    lines.append(f"  Test-majority-class acc (%): {fmt_val_ci(maj_pts, maj_lo, maj_hi)}")
    lines.append("  Model      | Accuracy (%) [95% CI]          | Kappa (%) [95% CI]             | Macro-F1 (%) [95% CI]" +
                 ("          | Matched Macro-F1(38) [95% CI]" if matched_labels is not None else ""))

    for mname in model_names:
        accs = [x[0] for x in pts[mname]]
        kaps = [x[1] for x in pts[mname]]
        mf1s = [x[2] for x in pts[mname]]
        # Mean across 5 seeds per bootstrap replicate (independent seed test splits averaged)
        b_avg = np.mean(boot_all_seeds[mname], axis=0)
        a_lo, a_hi = np.percentile(b_avg[:, 0], [2.5, 97.5])
        k_lo, k_hi = np.percentile(b_avg[:, 1], [2.5, 97.5])
        f_lo, f_hi = np.percentile(b_avg[:, 2], [2.5, 97.5])
        row_str = (
            f"  {mname:10s} | {fmt_val_ci(accs, a_lo, a_hi)} | "
            f"{fmt_val_ci(kaps, k_lo, k_hi)} | {fmt_val_ci(mf1s, f_lo, f_hi)}"
        )
        if matched_labels is not None:
            bm_avg = np.mean(boot_matched_seeds[mname], axis=0)
            m_lo, m_hi = np.percentile(bm_avg, [2.5, 97.5])
            row_str += f" | {fmt_val_ci(pts_matched[mname], m_lo, m_hi)}"
        lines.append(row_str)
    lines.append("")
    return lines, recalls


def run_temporal_regime(
    df: pd.DataFrame,
    feature_cols: list[str],
    kept_families: list[str],
    curve_lines: list[str],
) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    """Run 5-seed temporal <=2016 evaluation across all 5 models and all windows."""
    fam_to_idx = {f: i for i, f in enumerate(kept_families)}
    n_classes = len(kept_families)
    df = df.copy()
    df["_y"] = [fam_to_idx[f] for f in df["MalFamily"]]

    tr_df = df[df["_h_year"] <= 2016]
    te_df = df[df["_h_year"] > 2016]
    X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["_y"].to_numpy(dtype=np.int32)

    windows: list[tuple[str, pd.DataFrame]] = [
        ("2017", te_df[te_df["_h_window"] == "2017"]),
        ("2018", te_df[te_df["_h_window"] == "2018"]),
        ("2019-2020", te_df[te_df["_h_window"] == "2019-2020"]),
        ("2018_excl_6_15_2018", te_df[(te_df["_h_window"] == "2018") & (te_df["_h_str"] != "6/15/2018")]),
        ("POOLED_2017_2020", te_df),
        ("POOLED_2017_2020_excl_6_15_2018", te_df[te_df["_h_str"] != "6/15/2018"]),
    ]

    model_names = [m[0] for m in make_models(SEEDS[0])]
    # Predictions per window, seed, model
    win_preds: dict[str, dict[str, list[np.ndarray]]] = {
        wname: {m: [] for m in model_names} for wname, _ in windows
    }
    win_ytrue: dict[str, np.ndarray] = {}
    win_present: dict[str, np.ndarray] = {}
    for wname, wdf in windows:
        yw = wdf["_y"].to_numpy(dtype=np.int32)
        win_ytrue[wname] = yw
        win_present[wname] = np.unique(yw).astype(np.int32)

    lines = [f"=== REGIME: TEMPORAL <= 2016 (train={len(tr_df)}, test={len(te_df)}, families={n_classes}) ==="]
    n_sel_list: list[int] = []
    recalls_pooled = {m: np.zeros((len(SEEDS), n_classes), dtype=float) for m in model_names}

    for s_i, seed in enumerate(SEEDS):
        t0 = time.perf_counter()
        rfecv = fit_rfecv_only(X_tr, y_tr, seed)
        sel = rfecv.support_
        n_sel = int(sel.sum())
        n_sel_list.append(n_sel)
        if seed == 42:
            save_rfecv_curve(rfecv, "PRIMARY_TEMPORAL_cutoff_2016", curve_lines)

        X_tr_sel = X_tr[:, sel]
        fitted_models: list[tuple[str, object]] = []
        for mname, clf in make_models(seed):
            clf.fit(X_tr_sel, y_tr)
            fitted_models.append((mname, clf))

        for wname, wdf in windows:
            X_w_sel = wdf[feature_cols].to_numpy(dtype=np.float32)[:, sel]
            yw = win_ytrue[wname]
            for mname, clf in fitted_models:
                yp = clf.predict(X_w_sel).astype(np.int32)
                win_preds[wname][mname].append(yp)
                if wname == "POOLED_2017_2020":
                    cm_s = np.bincount(yw * n_classes + yp, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
                    tp = np.diag(cm_s)
                    sup = cm_s.sum(axis=1)
                    recalls_pooled[mname][s_i] = np.divide(tp, sup, out=np.zeros_like(tp, dtype=float), where=sup > 0) * 100.0

        lines.append(f"  [Seed {seed}] elapsed={time.perf_counter()-t0:.1f}s | n_sel={n_sel}/172")

    lines.append(f"\n  [Summary over 5 seeds | n_sel={np.mean(n_sel_list):.2f} +/- {np.std(n_sel_list, ddof=1):.2f}]")

    for wname, _ in windows:
        yw = win_ytrue[wname]
        pres = win_present[wname]
        n_w = len(yw)
        rng = np.random.default_rng(BOOT_SEED + sum(ord(c) for c in wname))
        boot_w = rng.multinomial(n_w, np.full(n_w, 1.0 / n_w), size=N_BOOT).astype(np.float64)

        # Point + bootstrap per seed
        maj_pt = 100.0 * float(np.bincount(yw, minlength=n_classes).max() / n_w)
        maj_boot = np.empty(N_BOOT, dtype=float)
        for b in range(N_BOOT):
            maj_boot[b] = 100.0 * float(np.bincount(yw, weights=boot_w[b], minlength=n_classes).max() / n_w)
        maj_lo, maj_hi = np.percentile(maj_boot, [2.5, 97.5])

        lines.append(f"\n  --- Window {wname} (n={n_w}, present_fams={len(pres)}) ---")
        lines.append(f"  Test-majority-class acc (%): {maj_pt:5.2f} [{maj_lo:5.2f}, {maj_hi:5.2f}]")
        lines.append("  Model      | Accuracy (%) [95% CI]          | Kappa (%) [95% CI]             | Macro-F1 present (%) [95% CI]")

        for mname in model_names:
            seed_pts = [point_metrics(yw, yp, n_classes, pres) for yp in win_preds[wname][mname]]
            accs = [x[0] for x in seed_pts]
            kaps = [x[1] for x in seed_pts]
            mf1s = [x[2] for x in seed_pts]

            # Paired bootstrap over the window's test rows, averaged across the 5 seeds per replicate
            boot_acc_sum = np.zeros(N_BOOT, dtype=float)
            boot_kap_sum = np.zeros(N_BOOT, dtype=float)
            boot_mf1_sum = np.zeros(N_BOOT, dtype=float)
            for s_i in range(len(SEEDS)):
                b_res, _ = bootstrap_metrics_for_seed(yw, {mname: win_preds[wname][mname][s_i]}, n_classes, pres, boot_w)
                boot_acc_sum += b_res[mname][:, 0]
                boot_kap_sum += b_res[mname][:, 1]
                boot_mf1_sum += b_res[mname][:, 2]
            boot_acc_mean = boot_acc_sum / len(SEEDS)
            boot_kap_mean = boot_kap_sum / len(SEEDS)
            boot_mf1_mean = boot_mf1_sum / len(SEEDS)

            a_lo, a_hi = np.percentile(boot_acc_mean, [2.5, 97.5])
            k_lo, k_hi = np.percentile(boot_kap_mean, [2.5, 97.5])
            f_lo, f_hi = np.percentile(boot_mf1_mean, [2.5, 97.5])
            lines.append(
                f"  {mname:10s} | {fmt_val_ci(accs, a_lo, a_hi)} | "
                f"{fmt_val_ci(kaps, k_lo, k_hi)} | {fmt_val_ci(mf1s, f_lo, f_hi)}"
            )

    lines.append("")
    return lines, recalls_pooled, win_present["POOLED_2017_2020"]


def build_dedup_table(df_shared: pd.DataFrame, df_dedup_raw: pd.DataFrame, kept_families: list[str]) -> str:
    vc_tr_b = df_shared[df_shared["_h_year"] <= 2016]["MalFamily"].value_counts()
    vc_te_b = df_shared[df_shared["_h_year"] > 2016]["MalFamily"].value_counts()
    vc_all_b = df_shared["MalFamily"].value_counts()

    vc_tr_a = df_dedup_raw[df_dedup_raw["_h_year"] <= 2016]["MalFamily"].value_counts()
    vc_te_a = df_dedup_raw[df_dedup_raw["_h_year"] > 2016]["MalFamily"].value_counts()
    vc_all_a = df_dedup_raw["MalFamily"].value_counts()

    lines = [
        "=== PER-FAMILY ROW COUNTS BEFORE AND AFTER (172-VECTOR, LABEL) DEDUP (cutoff<=2016) ===",
        f"Before dedup: {len(df_shared)} rows across {len(kept_families)} families.",
        f"After dedup (before dropping <3 family FakeNotify): {len(df_dedup_raw)} rows.",
        f"{'Family':30s} | {'Generic':7s} | {'PreTr':6s} | {'PreTe':6s} | {'PreTot':6s} | {'DedTr':6s} | {'DedTe':6s} | {'DedTot':6s} | {'Retain%':7s}",
        "-" * 102,
    ]
    rows_sort = sorted(kept_families, key=lambda f: -int(vc_all_b.get(f, 0)))
    for fam in rows_sort:
        pb_tr = int(vc_tr_b.get(fam, 0))
        pb_te = int(vc_te_b.get(fam, 0))
        pb_tot = int(vc_all_b.get(fam, 0))
        pa_tr = int(vc_tr_a.get(fam, 0))
        pa_te = int(vc_te_a.get(fam, 0))
        pa_tot = int(vc_all_a.get(fam, 0))
        ret = 100.0 * pa_tot / pb_tot if pb_tot > 0 else 0.0
        gen = "YES" if fam in GENERIC_FAMILIES else "no"
        lines.append(
            f"{fam:30s} | {gen:7s} | {pb_tr:6d} | {pb_te:6d} | {pb_tot:6d} | "
            f"{pa_tr:6d} | {pa_te:6d} | {pa_tot:6d} | {ret:6.1f}%"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    df_base, feature_cols = load_clean_base()
    df_shared, kept_fams = apply_cutoff_filter(df_base, 2016)

    # Collapse (172-vec, MalFamily) keeping earliest HighestModDate (before dropping <3 for table completeness)
    df_sorted = df_shared.sort_values("_h_date", kind="mergesort")
    df_dedup_raw = df_sorted.drop_duplicates(subset=feature_cols + ["MalFamily"], keep="first").copy()
    (RESULTS_DIR / "dedup_family_counts.txt").write_text(
        build_dedup_table(df_shared, df_dedup_raw, kept_fams), encoding="utf-8"
    )

    df_dedup, kept_fams_dedup, dedup_notes = make_dedup_dataset(df_shared, feature_cols, 2016)

    header_lines = [
        "=== 5-MODEL COMPARISON ACROSS RANDOM 70/30, DEDUP RANDOM 70/30, AND TEMPORAL (<=2016) ===",
        f"Library versions: numpy={np.__version__}, pandas={pd.__version__}, scikit-learn={sklearn.__version__}, "
        f"lightgbm={lgb.__version__}, xgboost={xgb.__version__}",
        f"Dataset: real_malware_v1.csv shared filtered set = {len(df_shared)} rows, {len(kept_fams)} families, {len(feature_cols)} features",
        f"Seeds: {SEEDS}",
        "RFECV: RandomForestClassifier(n_estimators=50), StratifiedKFold(cv=3, shuffle=True), step=5, scoring='accuracy' (fit on each regime's train set only)",
        "Models evaluated on identical RFECV-selected features per (regime, seed):",
        "  1. ET18      : ExtraTreesClassifier(n_estimators=18)",
        "  2. ET18_bal  : ExtraTreesClassifier(n_estimators=18, class_weight='balanced')",
        "  3. RF100     : RandomForestClassifier(n_estimators=100) [default n_estimators]",
        "  4. LightGBM  : LGBMClassifier(n_estimators=100, verbose=-1)",
        "  5. XGBoost   : XGBClassifier(n_estimators=100, tree_method='hist', eval_metric='mlogloss')",
        f"Bootstrap 95% CIs: B={N_BOOT} multinomial test-row resamples (paired across 5 seeds in Temporal; averaged across 5 seed test splits in Random regimes).",
        "Deviations: step=5 (vs step=1) and cv=3/n_estimators=50 as in baseline; dedup drops FakeNotify (1 row after dedup) for >=3 CV/split requirement.",
        "",
    ]

    # Top-3 family shares per window
    top3_lines = ["=== TOP-3 FAMILY SHARE PER WINDOW ==="]
    top3_lines.append(top3_share_line("Train <= 2016", df_shared[df_shared["_h_year"] <= 2016]["MalFamily"]))
    # Seed 42 random 30% test split family distribution
    sss42 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    _, te42 = next(sss42.split(df_shared[feature_cols], df_shared["MalFamily"]))
    top3_lines.append(top3_share_line("Random 30% Test (Seed 42)", df_shared.iloc[te42]["MalFamily"]))
    sss42_d = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    _, te42_d = next(sss42_d.split(df_dedup[feature_cols], df_dedup["MalFamily"]))
    top3_lines.append(top3_share_line("Dedup Random 30% Test (Seed 42)", df_dedup.iloc[te42_d]["MalFamily"]))

    te_df = df_shared[df_shared["_h_year"] > 2016]
    for wname, wdf in [
        ("Temporal 2017", te_df[te_df["_h_window"] == "2017"]),
        ("Temporal 2018", te_df[te_df["_h_window"] == "2018"]),
        ("Temporal 2018_excl_6_15_2018", te_df[(te_df["_h_window"] == "2018") & (te_df["_h_str"] != "6/15/2018")]),
        ("Temporal 2019-2020", te_df[te_df["_h_window"] == "2019-2020"]),
        ("Temporal POOLED_2017_2020", te_df),
        ("Temporal POOLED_excl_6_15", te_df[te_df["_h_str"] != "6/15/2018"]),
    ]:
        top3_lines.append(top3_share_line(wname, wdf["MalFamily"]))
    top3_lines.append("")

    curve_lines: list[str] = []

    # 1. Temporal <= 2016
    temp_lines, temp_recalls, pooled_2017p_labels = run_temporal_regime(df_shared, feature_cols, kept_fams, curve_lines)

    # 2. Random 70/30 (with matched Macro-F1 on the 38 families present in 2017-2020)
    rand_lines, rand_recalls = run_random_regime(
        "RANDOM_70_30_FULL", df_shared, feature_cols, kept_fams,
        matched_labels=pooled_2017p_labels, curve_lines=curve_lines,
    )

    # 3. Dedup Random 70/30
    dedup_rand_lines, _ = run_random_regime(
        "DEDUP_RANDOM_70_30", df_dedup, feature_cols, kept_fams_dedup,
        matched_labels=None, curve_lines=None,
    )

    # Per-family recall comparison (temporal vs random) for families with >=30 test rows in 2017+
    vc_tr16 = df_shared[df_shared["_h_year"] <= 2016]["MalFamily"].value_counts()
    vc_te17p = df_shared[df_shared["_h_year"] > 2016]["MalFamily"].value_counts()
    sss42_counts = df_shared.iloc[te42]["MalFamily"].value_counts()
    fams_ge30 = sorted([f for f, c in vc_te17p.items() if int(c) >= 30], key=lambda f: -int(vc_te17p[f]))

    model_names = [m[0] for m in make_models(SEEDS[0])]
    pf_lines = [
        "=== PER-FAMILY RECALL (% MEAN OVER 5 SEEDS): TEMPORAL (2017-2020) VS RANDOM 70/30 ===",
        f"Filtered to families with >= 30 test rows in 2017-2020 ({len(fams_ge30)} families).",
        f"{'Family':28s} | {'Gen':3s} | {'Tr<=16':6s} | {'Te17+':5s} | {'RandTe':6s} | "
        + " | ".join([f"T_{m:8s}" for m in model_names])
        + " || "
        + " | ".join([f"R_{m:8s}" for m in model_names]),
        "-" * 185,
    ]
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    for fam in fams_ge30:
        fi = fam_to_idx[fam]
        gen = "YES" if fam in GENERIC_FAMILIES else "no"
        t_vals = " | ".join([f"{temp_recalls[m][:, fi].mean():10.2f}" for m in model_names])
        r_vals = " | ".join([f"{rand_recalls[m][:, fi].mean():10.2f}" for m in model_names])
        pf_lines.append(
            f"{fam:28s} | {gen:3s} | {int(vc_tr16.get(fam, 0)):6d} | {int(vc_te17p[fam]):5d} | "
            f"{int(sss42_counts.get(fam, 0)):6d} | {t_vals} || {r_vals}"
        )

    (RESULTS_DIR / "per_family_temporal_vs_random.txt").write_text("\n".join(pf_lines) + "\n", encoding="utf-8")
    (RESULTS_DIR / "rfecv_curve_seed42.txt").write_text("\n".join(curve_lines) + "\n", encoding="utf-8")

    all_out = header_lines + top3_lines + dedup_notes + temp_lines + rand_lines + dedup_rand_lines
    all_out.append(f"Total elapsed: {time.perf_counter() - t_all:.1f}s")
    (RESULTS_DIR / "model_comparison_cutoff_2016.txt").write_text("\n".join(all_out) + "\n", encoding="utf-8")

    print(f"Completed 5-model comparison in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()

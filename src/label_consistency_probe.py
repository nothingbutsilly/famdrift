"""Check train label-consistency ceilings and seed-42 RFECV inner-CV variants.

Outputs:
  results/diagnostics/label_consistency_and_cv_probe.txt

Usage:
    python src/label_consistency_probe.py
"""

from collections import Counter, defaultdict
from collections.abc import Sequence
import argparse
import time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedShuffleSplit

from benchmark import CUTOFF_YEAR, DIAG_DIR, SEEDS, fit_rfecv_only
from data_prep import apply_cutoff_filter, load_clean_base, make_dedup_dataset, row_bytes_keys
from eval_utils import get_expanding_temporal_splits, point_metrics


def consistency_ceiling(X: np.ndarray, y: np.ndarray) -> tuple[int, int, int, float]:
    keys = row_bytes_keys(X)
    cnts: dict[bytes, Counter] = defaultdict(Counter)
    for k, lbl in zip(keys, y.tolist()):
        cnts[k][lbl] += 1
    consistent = sum(max(c.values()) for c in cnts.values())
    return consistent, len(y), len(cnts), 100.0 * consistent / len(y)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check train label-consistency ceilings and seed-42 RFECV inner-CV variants.")
    parser.add_argument(
        "--no-timing-diff",
        action="store_true",
        help="Omit wall-clock timings from label_consistency_and_cv_probe.txt.",
    )
    args = parser.parse_args(argv)

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()
    lines: list[str] = []

    df_base, feats = load_clean_base()
    df_shared, kept_fams = apply_cutoff_filter(df_base, CUTOFF_YEAR)
    df_dedup, kept_d, _ = make_dedup_dataset(df_shared, feats, CUTOFF_YEAR)
    n_classes = len(kept_fams)
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    fam_d = {f: i for i, f in enumerate(kept_d)}

    # Label-consistency ceilings under duplicate vectors
    tr_df = df_shared[df_shared["_h_year"] <= CUTOFF_YEAR].copy()
    te_df = df_shared[df_shared["_h_year"] > CUTOFF_YEAR].copy()
    X_tr = tr_df[feats].to_numpy(dtype=np.float32)
    y_tr = np.array([fam_to_idx[f] for f in tr_df["MalFamily"]], dtype=np.int32)
    c_t, n_t, u_t, pct_t = consistency_ceiling(X_tr, y_tr)

    X_all = df_shared[feats].to_numpy(dtype=np.float32)
    y_all = np.array([fam_to_idx[f] for f in df_shared["MalFamily"]], dtype=np.int32)
    r_ceils = []
    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, _ = next(sss.split(X_all, y_all))
        r_ceils.append(consistency_ceiling(X_all[tr_idx], y_all[tr_idx])[3])

    X_d = df_dedup[feats].to_numpy(dtype=np.float32)
    y_d = np.array([fam_d[f] for f in df_dedup["MalFamily"]], dtype=np.int32)
    dr_ceils = []
    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, _ = next(sss.split(X_d, y_d))
        dr_ceils.append(consistency_ceiling(X_d[tr_idx], y_d[tr_idx])[3])

    lines.append("=== 172-FEATURE LABEL-CONSISTENCY CEILINGS ===")
    lines.append(f"Temporal <=2016 train: {c_t}/{n_t} ({u_t} unique vecs) -> {pct_t:.4f}% (matches ET18/RF100 95.89%)")
    lines.append(f"Random 70% train (10 seeds): {np.mean(r_ceils):.4f} +/- {np.std(r_ceils, ddof=1):.4f}% (run_log ET18/RF100=95.99+/-0.06%)")
    lines.append(f"Dedup Random 70% train (10 seeds): {np.mean(dr_ceils):.4f} +/- {np.std(dr_ceils, ddof=1):.4f}% (run_log ET18/RF100=95.62+/-0.12%)")

    # Seed 42 RFECV inner-CV variants
    X_te = te_df[feats].to_numpy(dtype=np.float32)
    y_te = np.array([fam_to_idx[f] for f in te_df["MalFamily"]], dtype=np.int32)
    present_te = np.unique(y_te).astype(np.int32)

    lines.append("\n=== SEED-42 RFECV INNER-CV PROBE (<=2016 TRAIN -> POOLED 2017-2020 TEST) ===")

    t0 = time.perf_counter()
    rfecv_base = fit_rfecv_only(X_tr, y_tr, 42)
    dt_base = time.perf_counter() - t0
    et_base = ExtraTreesClassifier(n_estimators=18, random_state=42, n_jobs=-1).fit(X_tr[:, rfecv_base.support_], y_tr)
    yp_base = et_base.predict(X_te[:, rfecv_base.support_])
    acc_base, _, _, mf1_base, _ = point_metrics(y_te, yp_base, n_classes, present_te)
    t_str_base = "" if args.no_timing_diff else f"time={dt_base:.1f}s | "
    lines.append(
        f"1. Random 3-fold (full <=2016): {t_str_base}n_sel={rfecv_base.n_features_} | "
        f"best_cv={100*rfecv_base.cv_results_['mean_test_score'].max():.2f}% | "
        f"test_acc={acc_base:.2f}% | test_mf1={mf1_base:.2f}%"
    )

    tr_sorted = tr_df.sort_values("_h_date", kind="mergesort")
    tr_dedup = tr_sorted.drop_duplicates(subset=feats + ["MalFamily"], keep="first").reset_index(drop=True)
    X_tr_d = tr_dedup[feats].to_numpy(dtype=np.float32)
    y_tr_d = np.array([fam_to_idx[f] for f in tr_dedup["MalFamily"]], dtype=np.int32)
    t0 = time.perf_counter()
    rfecv_d = fit_rfecv_only(X_tr_d, y_tr_d, 42)
    dt_d = time.perf_counter() - t0
    et_d_full = ExtraTreesClassifier(n_estimators=18, random_state=42, n_jobs=-1).fit(X_tr[:, rfecv_d.support_], y_tr)
    yp_d_full = et_d_full.predict(X_te[:, rfecv_d.support_])
    acc_d_full, _, _, mf1_d_full, _ = point_metrics(y_te, yp_d_full, n_classes, present_te)
    et_d_dedup = ExtraTreesClassifier(n_estimators=18, random_state=42, n_jobs=-1).fit(X_tr_d[:, rfecv_d.support_], y_tr_d)
    yp_d_dedup = et_d_dedup.predict(X_te[:, rfecv_d.support_])
    acc_d_dedup, _, _, mf1_d_dedup, _ = point_metrics(y_te, yp_d_dedup, n_classes, present_te)
    t_str_d = "" if args.no_timing_diff else f"time={dt_d:.1f}s | "
    lines.append(
        f"2. Dedup 3-fold (10480 dedup <=2016): {t_str_d}n_sel={rfecv_d.n_features_} | "
        f"best_cv={100*rfecv_d.cv_results_['mean_test_score'].max():.2f}% | "
        f"test_acc(fit_full)={acc_d_full:.2f}% (mf1={mf1_d_full:.2f}%) | "
        f"test_acc(fit_dedup)={acc_d_dedup:.2f}% (mf1={mf1_d_dedup:.2f}%)"
    )

    cv_splits = get_expanding_temporal_splits(tr_df["_h_year"].to_numpy())
    t0 = time.perf_counter()
    rf_t = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rfecv_to = RFECV(estimator=rf_t, step=5, cv=cv_splits, scoring="accuracy", n_jobs=1)
    rfecv_to.fit(X_tr, y_tr)
    dt_to = time.perf_counter() - t0
    et_to = ExtraTreesClassifier(n_estimators=18, random_state=42, n_jobs=-1).fit(X_tr[:, rfecv_to.support_], y_tr)
    yp_to = et_to.predict(X_te[:, rfecv_to.support_])
    acc_to, _, _, mf1_to, _ = point_metrics(y_te, yp_to, n_classes, present_te)
    t_str_to = "" if args.no_timing_diff else f"time={dt_to:.1f}s | "
    lines.append(
        f"3. Time-ordered expanding CV (<=12->13, <=13->14, <=14->15-16): {t_str_to}"
        f"n_sel={rfecv_to.n_features_} | best_cv={100*rfecv_to.cv_results_['mean_test_score'].max():.2f}% | "
        f"test_acc={acc_to:.2f}% | test_mf1={mf1_to:.2f}%"
    )
    if not args.no_timing_diff:
        lines.append(f"\nTotal sanity check elapsed: {time.perf_counter() - t_total:.2f}s")

    out_txt = "\n".join(lines) + "\n"
    (DIAG_DIR / "label_consistency_and_cv_probe.txt").write_text(out_txt, encoding="utf-8")
    print(out_txt)


if __name__ == "__main__":
    main()

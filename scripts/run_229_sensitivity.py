"""Audit '2/29/2008' / Earliest==Highest date clusters and run ET18 sensitivity with '2/29/2008' kept.

Reproduces:
  - Item C.7: Reconciliation of 898 raw '2/29/2008' rows across Steps 1-4.
  - Item C.8: Impact on >=20 train-window family threshold (67 -> 68 families, adding SmForw)
              and 10-seed ET18 headline benchmark (random 70/30, pooled temporal, dedup random
              matched-to-temporal, dedup temporal) with fixed row & date-clustered 95% CIs.
  - Item C.9: EarliestModDate == HighestModDate cluster analysis (1980 defaults & top clusters).

Outputs:
  results/audit_2008_date_clusters.txt
  results/sensitivity_keep_2_29_2008.csv

Usage:
    .venv/Scripts/python.exe scripts/run_229_sensitivity.py
"""

import time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedShuffleSplit

from run_all import (
    BOOT_SEED,
    CUTOFF_YEAR,
    N_BOOT,
    RESULTS_DIR,
    SEEDS,
    bootstrap_from_weights,
    build_date_cluster_boot_weights,
    build_row_boot_weights,
    build_shared_date_cluster_mult,
    fit_rfecv_only,
    point_metrics,
)
from run_temporal_suite import (
    MANIFEST_NULL_CHECK_COLS,
    NUMERIC_MAPPED_COLS,
    apply_cutoff_filter,
    make_dedup_dataset,
)
from step0_step1_prepare import load_real_malware


def load_base_keep_229() -> tuple[pd.DataFrame, list[str]]:
    df = load_real_malware()
    cols = list(df.columns)
    perm_cols = cols[cols.index("ACCEPT_HANDOVER") : cols.index("WRITE_VOICEMAIL") + 1]
    feats = NUMERIC_MAPPED_COLS + perm_cols
    assert len(feats) == 172

    df = df[df["MalFamily"].notna()].copy()
    df = df[df[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)].copy()
    raw_h = df["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    valid = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)
    df = df[valid].copy()
    df["_h_date"] = parsed_h[valid]
    df["_h_year"] = parsed_h[valid].dt.year.astype(int)
    df["_h_str"] = raw_h[valid]
    df["_h_window"] = np.where(df["_h_year"].isin([2019, 2020]), "2019-2020", df["_h_year"].astype(str))
    return df, feats


def build_audit_text(df_raw: pd.DataFrame) -> str:
    lines: list[str] = []
    raw_h = df_raw["HighestModDate"].astype(str).str.strip()
    raw_e = df_raw["EarliestModDate"].astype(str).str.strip()
    m_229 = raw_h == "2/29/2008"
    m1 = df_raw["MalFamily"].notna()
    m2 = df_raw[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    m3 = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)

    lines.append("=== ITEM C.7: RECONCILIATION OF 898 RAW '2/29/2008' ROWS ===")
    lines.append(f"Raw HighestModDate == '2/29/2008': {int(m_229.sum())}")
    lines.append(f"  Dropped at Step 1 (null MalFamily):                    {int((m_229 & ~m1).sum())}")
    lines.append(f"  Dropped at Step 2 (manifest null, given Step 1 ok):    {int((m_229 & m1 & ~m2).sum())}")
    lines.append(f"  Dropped at Step 3 (invalid/range date, given 1-2 ok):  {int((m_229 & m1 & m2 & ~m3).sum())}")
    lines.append(f"  Remaining at Step 4 (dropped by '2/29/2008' filter):   {int((m_229 & m1 & m2 & m3).sum())}")

    lines.append("\n=== ITEM C.9: EARLIEST == HIGHEST DATE CLUSTERS (RAW 41,382 ROWS) ===")
    lines.append(f"Overall EarliestModDate == HighestModDate: {int((raw_e == raw_h).sum())} / {len(df_raw)} ({100.0 * (raw_e == raw_h).mean():.2f}%)")
    lines.append("\n1980 HighestModDate values:")
    for dt in raw_h[raw_h.str.contains("1980", na=False)].value_counts().index:
        sub_e = raw_e[raw_h == dt]
        lines.append(f"  {dt!r:12s}: n={len(sub_e):4d}, Earliest==Highest={int((sub_e == dt).sum()):4d} ({100.0 * (sub_e == dt).mean():.2f}%)")

    lines.append("\nTop 20 HighestModDate clusters:")
    for dt, cnt in raw_h.value_counts().head(20).items():
        eq_cnt = int((raw_e[raw_h == dt] == dt).sum())
        top_e = raw_e[raw_h == dt].value_counts().head(2).to_dict()
        lines.append(f"  {dt:12s}: n={int(cnt):4d}, Earliest==Highest={eq_cnt:4d} ({100.0 * eq_cnt / cnt:6.2f}%), top_Earliest={top_e}")

    vc_all = raw_h.value_counts()
    n_ge20_85 = sum(
        1 for dt, cnt in vc_all[vc_all >= 20].items()
        if (raw_e[raw_h == dt] == dt).sum() / cnt >= 0.85
    )
    lines.append(f"\nDate clusters with n>=20 and Earliest==Highest >= 85%: {n_ge20_85} / {int((vc_all >= 20).sum())}")
    return "\n".join(lines) + "\n"


def summarize_row(
    regime: str,
    window: str,
    n_rows: int,
    n_fams: int,
    n_dates: int,
    pts: list[tuple[float, float, float, float, float]],
    rb_list: list[np.ndarray],
    db_list: list[np.ndarray],
    train_maj_acc: float,
    test_maj_acc: float,
) -> dict:
    rb_avg = np.mean(rb_list, axis=0)
    db_avg = np.mean(db_list, axis=0)
    r_lo, r_hi = np.percentile(rb_avg, 2.5, axis=0), np.percentile(rb_avg, 97.5, axis=0)
    d_lo, d_hi = np.percentile(db_avg, 2.5, axis=0), np.percentile(db_avg, 97.5, axis=0)
    return {
        "regime": regime,
        "window": window,
        "model": "ET18",
        "n_rows": n_rows,
        "n_present_fams": n_fams,
        "n_unique_dates": n_dates,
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
        "mf1_present_mean": round(float(np.mean([p[3] for p in pts])), 4),
        "mf1_present_std": round(float(np.std([p[3] for p in pts], ddof=1)), 4),
        "mf1_present_row_ci_lo": round(float(r_lo[3]), 4),
        "mf1_present_row_ci_hi": round(float(r_hi[3]), 4),
        "mf1_present_date_ci_lo": round(float(d_lo[3]), 4),
        "mf1_present_date_ci_hi": round(float(d_hi[3]), 4),
        "test_maj_acc": round(float(test_maj_acc), 4),
        "train_maj_acc": round(float(train_maj_acc), 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    df_raw = load_real_malware()
    audit_txt = build_audit_text(df_raw)
    del df_raw
    (RESULTS_DIR / "audit_2008_date_clusters.txt").write_text(audit_txt, encoding="utf-8")

    df_base_229, feats = load_base_keep_229()
    df_shared, kept_fams = apply_cutoff_filter(df_base_229, CUTOFF_YEAR)
    n_classes = len(kept_fams)
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    df_dedup, kept_fams_dedup, dedup_notes = make_dedup_dataset(df_shared, feats, CUTOFF_YEAR)
    n_classes_dedup = len(kept_fams_dedup)
    fam_to_idx_dedup = {f: i for i, f in enumerate(kept_fams_dedup)}
    print(
        f"Keep 2/29/2008 -> full rows={len(df_shared)} fams={n_classes} "
        f"(train={int((df_shared['_h_year']<=CUTOFF_YEAR).sum())}, test={int((df_shared['_h_year']>CUTOFF_YEAR).sum())}) | "
        f"dedup rows={len(df_dedup)} fams={n_classes_dedup}",
        flush=True,
    )
    print("\n".join(dedup_notes), flush=True)

    results: list[dict] = []

    # 1. Temporal POOLED_2017_2020 & excl_SMSreg
    tr_df = df_shared[df_shared["_h_year"] <= CUTOFF_YEAR]
    te_df = df_shared[df_shared["_h_year"] > CUTOFF_YEAR]
    X_tr = tr_df[feats].to_numpy(dtype=np.float32)
    y_tr = np.array([fam_to_idx[f] for f in tr_df["MalFamily"]], dtype=np.int32)
    train_maj = int(np.bincount(y_tr, minlength=n_classes).argmax())

    temp_windows = [
        ("POOLED_2017_2020", te_df),
        ("POOLED_2017_2020_excl_SMSreg", te_df[te_df["MalFamily"] != "SMSreg"]),
    ]
    win_preds = {wn: [] for wn, _ in temp_windows}
    for seed in SEEDS:
        t0 = time.perf_counter()
        rfecv = fit_rfecv_only(X_tr, y_tr, seed)
        sel = rfecv.support_
        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1).fit(X_tr[:, sel], y_tr)
        for wn, wdf in temp_windows:
            Xw = wdf[feats].to_numpy(dtype=np.float32)[:, sel]
            win_preds[wn].append(et.predict(Xw).astype(np.int32))
        print(f"temporal keep-229 seed={seed} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    for wn, wdf in temp_windows:
        yw = np.array([fam_to_idx[f] for f in wdf["MalFamily"]], dtype=np.int32)
        pres = np.unique(yw).astype(np.int32)
        row_bw = build_row_boot_weights(len(yw), BOOT_SEED + 5000 + sum(ord(c) for c in wn))
        date_bw, n_dates = build_date_cluster_boot_weights(wdf["_h_str"].to_numpy(), BOOT_SEED + 5777 + sum(ord(c) for c in wn))
        pts = [point_metrics(yw, yp, n_classes, pres) for yp in win_preds[wn]]
        rb_list, db_list = [], []
        for yp in win_preds[wn]:
            rb, _, _ = bootstrap_from_weights(yw, {"ET18": yp}, n_classes, pres, row_bw, train_maj)
            db, _, _ = bootstrap_from_weights(yw, {"ET18": yp}, n_classes, pres, date_bw, train_maj)
            rb_list.append(rb["ET18"])
            db_list.append(db["ET18"])
        tr_maj_acc = 100.0 * float((yw == train_maj).mean())
        results.append(summarize_row("temporal_le2016", wn, len(yw), len(pres), n_dates, pts, rb_list, db_list, tr_maj_acc, pts[0][4]))

    # 2. Random 70/30
    X_all = df_shared[feats].to_numpy(dtype=np.float32)
    y_all = np.array([fam_to_idx[f] for f in df_shared["MalFamily"]], dtype=np.int32)
    all_labels = np.arange(n_classes, dtype=np.int32)
    matched_temp_labels = np.unique([fam_to_idx[f] for f in te_df["MalFamily"]]).astype(np.int32)
    rand_date_mult, rand_date_inv, _ = build_shared_date_cluster_mult(df_shared["_h_str"].to_numpy(), BOOT_SEED + 5333)
    r_pts, r_m_pts, r_rb, r_db, r_m_rb, r_m_db, r_nd, r_tmaj, r_trmaj = [], [], [], [], [], [], [], [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, te_idx = next(sss.split(X_all, y_all))
        rfecv = fit_rfecv_only(X_all[tr_idx], y_all[tr_idx], seed)
        sel = rfecv.support_
        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1).fit(X_all[tr_idx][:, sel], y_all[tr_idx])
        yp = et.predict(X_all[te_idx][:, sel]).astype(np.int32)
        yt = y_all[te_idx]
        tr_maj = int(np.bincount(y_all[tr_idx], minlength=n_classes).argmax())
        r_nd.append(int(df_shared["_h_str"].iloc[te_idx].nunique()))
        pm = point_metrics(yt, yp, n_classes, all_labels)
        r_pts.append(pm)
        r_tmaj.append(pm[4])
        r_trmaj.append(100.0 * float((yt == tr_maj).mean()))
        r_m_pts.append(point_metrics(yt, yp, n_classes, matched_temp_labels))
        bw = build_row_boot_weights(len(yt), BOOT_SEED + 5100 + seed)
        dbw = rand_date_mult[:, rand_date_inv[te_idx]]
        bo, _, _ = bootstrap_from_weights(yt, {"ET18": yp}, n_classes, all_labels, bw, tr_maj)
        dbo, _, _ = bootstrap_from_weights(yt, {"ET18": yp}, n_classes, all_labels, dbw, tr_maj)
        bm, _, _ = bootstrap_from_weights(yt, {"ET18": yp}, n_classes, matched_temp_labels, bw, tr_maj)
        dbm, _, _ = bootstrap_from_weights(yt, {"ET18": yp}, n_classes, matched_temp_labels, dbw, tr_maj)
        r_rb.append(bo["ET18"]); r_db.append(dbo["ET18"])
        r_m_rb.append(bm["ET18"]); r_m_db.append(dbm["ET18"])
        print(f"random keep-229 seed={seed} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    results.append(summarize_row(
        "random_70_30", f"all_{n_classes}_families", len(yt), n_classes, int(round(np.mean(r_nd))),
        r_pts, r_rb, r_db, float(np.mean(r_trmaj)), float(np.mean(r_tmaj)),
    ))
    results.append(summarize_row(
        "random_70_30", f"matched_2017_2020_{len(matched_temp_labels)}_fams", len(yt), len(matched_temp_labels),
        int(round(np.mean(r_nd))), r_m_pts, r_m_rb, r_m_db, float(np.mean(r_trmaj)), float(np.mean(r_tmaj)),
    ))

    # 3. Dedup Random (matched to dedup temporal present fams) & Dedup Temporal
    X_d = df_dedup[feats].to_numpy(dtype=np.float32)
    y_d = np.array([fam_to_idx_dedup[f] for f in df_dedup["MalFamily"]], dtype=np.int32)
    all_labels_d = np.arange(n_classes_dedup, dtype=np.int32)
    tr_dd = df_dedup[df_dedup["_h_year"] <= CUTOFF_YEAR]
    te_dd = df_dedup[df_dedup["_h_year"] > CUTOFF_YEAR]
    dedup_temp_labels = np.array(sorted({fam_to_idx_dedup[f] for f in te_dd["MalFamily"]}), dtype=np.int32)
    dedup_date_mult, dedup_date_inv, _ = build_shared_date_cluster_mult(df_dedup["_h_str"].to_numpy(), BOOT_SEED + 5444)

    dr_pts, dr_m_pts, dr_rb, dr_db, dr_m_rb, dr_m_db = [], [], [], [], [], []
    dr_nd, dr_m_nd, dr_m_nr, dr_tmaj, dr_trmaj, dr_m_tmaj, dr_m_trmaj = [], [], [], [], [], [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, te_idx = next(sss.split(X_d, y_d))
        rfecv = fit_rfecv_only(X_d[tr_idx], y_d[tr_idx], seed)
        sel = rfecv.support_
        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1).fit(X_d[tr_idx][:, sel], y_d[tr_idx])
        yp = et.predict(X_d[te_idx][:, sel]).astype(np.int32)
        yt = y_d[te_idx]
        tr_maj = int(np.bincount(y_d[tr_idx], minlength=n_classes_dedup).argmax())

        mask_m = np.isin(yt, dedup_temp_labels)
        yt_m, yp_m, te_idx_m = yt[mask_m], yp[mask_m], te_idx[mask_m]

        pm = point_metrics(yt, yp, n_classes_dedup, all_labels_d)
        pm_m = point_metrics(yt_m, yp_m, n_classes_dedup, dedup_temp_labels)
        dr_pts.append(pm); dr_m_pts.append(pm_m)
        dr_nd.append(int(df_dedup["_h_str"].iloc[te_idx].nunique()))
        dr_m_nd.append(int(df_dedup["_h_str"].iloc[te_idx_m].nunique()))
        dr_m_nr.append(int(mask_m.sum()))
        dr_tmaj.append(pm[4]); dr_trmaj.append(100.0 * float((yt == tr_maj).mean()))
        dr_m_tmaj.append(pm_m[4]); dr_m_trmaj.append(100.0 * float((yt_m == tr_maj).mean()))

        bw = build_row_boot_weights(len(yt), BOOT_SEED + 5200 + seed)
        dbw = dedup_date_mult[:, dedup_date_inv[te_idx]]
        bo, _, _ = bootstrap_from_weights(yt, {"ET18": yp}, n_classes_dedup, all_labels_d, bw, tr_maj)
        dbo, _, _ = bootstrap_from_weights(yt, {"ET18": yp}, n_classes_dedup, all_labels_d, dbw, tr_maj)
        dr_rb.append(bo["ET18"]); dr_db.append(dbo["ET18"])

        bw_m = build_row_boot_weights(len(yt_m), BOOT_SEED + 5300 + seed)
        dbw_m = dedup_date_mult[:, dedup_date_inv[te_idx_m]]
        bm, _, _ = bootstrap_from_weights(yt_m, {"ET18": yp_m}, n_classes_dedup, dedup_temp_labels, bw_m, tr_maj)
        dbm, _, _ = bootstrap_from_weights(yt_m, {"ET18": yp_m}, n_classes_dedup, dedup_temp_labels, dbw_m, tr_maj)
        dr_m_rb.append(bm["ET18"]); dr_m_db.append(dbm["ET18"])
        print(f"dedup_random keep-229 seed={seed} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    results.append(summarize_row(
        "dedup_random_70_30", f"all_{n_classes_dedup}_families", len(yt), n_classes_dedup, int(round(np.mean(dr_nd))),
        dr_pts, dr_rb, dr_db, float(np.mean(dr_trmaj)), float(np.mean(dr_tmaj)),
    ))
    results.append(summarize_row(
        "dedup_random_70_30", f"matched_dedup_{len(dedup_temp_labels)}_fams", int(round(np.mean(dr_m_nr))),
        len(dedup_temp_labels), int(round(np.mean(dr_m_nd))), dr_m_pts, dr_m_rb, dr_m_db,
        float(np.mean(dr_m_trmaj)), float(np.mean(dr_m_tmaj)),
    ))

    X_tr_dd = tr_dd[feats].to_numpy(dtype=np.float32)
    y_tr_dd = np.array([fam_to_idx_dedup[f] for f in tr_dd["MalFamily"]], dtype=np.int32)
    X_te_dd = te_dd[feats].to_numpy(dtype=np.float32)
    y_te_dd = np.array([fam_to_idx_dedup[f] for f in te_dd["MalFamily"]], dtype=np.int32)
    tr_maj_dd = int(np.bincount(y_tr_dd, minlength=n_classes_dedup).argmax())
    dd_preds = []
    for seed in SEEDS:
        t0 = time.perf_counter()
        rfecv = fit_rfecv_only(X_tr_dd, y_tr_dd, seed)
        sel = rfecv.support_
        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1).fit(X_tr_dd[:, sel], y_tr_dd)
        dd_preds.append(et.predict(X_te_dd[:, sel]).astype(np.int32))
        print(f"dedup_temporal keep-229 seed={seed} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    dd_rbw = build_row_boot_weights(len(y_te_dd), BOOT_SEED + 5555)
    dd_dbw, dd_nd = build_date_cluster_boot_weights(te_dd["_h_str"].to_numpy(), BOOT_SEED + 5666)
    dd_pts = [point_metrics(y_te_dd, yp, n_classes_dedup, dedup_temp_labels) for yp in dd_preds]
    dd_rb, dd_db = [], []
    for yp in dd_preds:
        rb, _, _ = bootstrap_from_weights(y_te_dd, {"ET18": yp}, n_classes_dedup, dedup_temp_labels, dd_rbw, tr_maj_dd)
        db, _, _ = bootstrap_from_weights(y_te_dd, {"ET18": yp}, n_classes_dedup, dedup_temp_labels, dd_dbw, tr_maj_dd)
        dd_rb.append(rb["ET18"]); dd_db.append(db["ET18"])
    results.append(summarize_row(
        "dedup_temporal_le2016", "POOLED_2017_2020", len(y_te_dd), len(dedup_temp_labels), dd_nd,
        dd_pts, dd_rb, dd_db, 100.0 * float((y_te_dd == tr_maj_dd).mean()), dd_pts[0][4],
    ))

    out_df = pd.DataFrame(results)
    out_df.to_csv(RESULTS_DIR / "sensitivity_keep_2_29_2008.csv", index=False)
    print(f"\nCompleted 2/29/2008 sensitivity in {time.perf_counter() - t_total:.1f}s")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()

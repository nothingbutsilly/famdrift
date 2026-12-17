"""Diagnostics for all-172 vs RFECV, time-ordered CV (seeds 42-46), and the 6/15/2018 cluster.

Usage:
    python src/cv_and_batch_diagnostics.py
"""

from collections.abc import Sequence
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV

from benchmark import CUTOFF_YEAR, DIAG_DIR, SEEDS, fit_rfecv_only
from data_prep import apply_cutoff_filter, load_clean_base, load_real_malware
from eval_utils import get_expanding_temporal_splits, point_metrics


def eval_split(
    yt: np.ndarray,
    yp: np.ndarray,
    sms_idx: int,
    present: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    no_sms = yt != sms_idx
    sms_m = yt == sms_idx
    acc, _, _, mf1, _ = point_metrics(yt, yp, n_classes, present)
    return {
        "acc": acc,
        "acc_excl_smsreg": 100.0 * float((yp[no_sms] == yt[no_sms]).mean()),
        "mf1": mf1,
        "sms_correct": int((yp[sms_m] == sms_idx).sum()),
        "sms_total": int(sms_m.sum()),
        "sms_pred_total": int((yp == sms_idx).sum()),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Diagnostics for all-172 vs RFECV, time-ordered CV, and 6/15/2018 cluster.")
    parser.add_argument(
        "--no-timing-diff",
        action="store_true",
        help="Omit wall-clock Elapsed line from cv_and_june15_audit.txt.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    df_raw = load_real_malware()
    df_base, feats = load_clean_base()
    df_shared, kept_fams = apply_cutoff_filter(df_base, CUTOFF_YEAR)
    n_classes = len(kept_fams)
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    sms_idx = fam_to_idx["SMSreg"]

    # 6/15/2018 cluster composition audit
    raw_615 = df_raw[df_raw["HighestModDate"].astype(str).str.strip() == "6/15/2018"]
    te_df = df_shared[df_shared["_h_year"] > CUTOFF_YEAR].copy()
    sh_615 = te_df[te_df["_h_str"] == "6/15/2018"].copy()

    lines = ["=== 6/15/2018 CLUSTER AUDIT ==="]
    lines.append(f"Raw 6/15/2018 rows: {len(raw_615)} (distinct MalFamily: {raw_615['MalFamily'].nunique()})")
    lines.append(
        f"Shared (>2016) 6/15/2018 rows: {len(sh_615)} / {len(te_df)} "
        f"({100.0 * len(sh_615) / len(te_df):.2f}% of pooled temporal test; "
        f"{100.0 * len(sh_615) / int((te_df['_h_year'] == 2018).sum()):.2f}% of 2018 window)"
    )
    lines.append(f"Shared 6/15/2018 distinct families: {sh_615['MalFamily'].nunique()}")
    lines.append(f"Shared 6/15/2018 EarliestModDate breakdown: {sh_615['EarliestModDate'].astype(str).str.strip().value_counts().to_dict()}")
    lines.append("\nPer-family counts on shared 6/15/2018 (vs total pooled temporal test for that family):")
    vc_sh = sh_615["MalFamily"].value_counts()
    vc_te = te_df["MalFamily"].value_counts()
    vc_raw = raw_615["MalFamily"].fillna("<NULL>").value_counts()
    fam_rows = []
    for fam in vc_sh.index:
        c615 = int(vc_sh[fam])
        ctot = int(vc_te[fam])
        fam_rows.append({
            "family": fam,
            "shared_6_15_2018": c615,
            "pooled_2017_2020": ctot,
            "share_of_family_test_pct": round(100.0 * c615 / ctot, 2),
            "raw_6_15_2018": int(vc_raw.get(fam, 0)),
        })
    fam_615_df = pd.DataFrame(fam_rows)
    lines.append(fam_615_df.to_string(index=False))

    # All-172 baseline vs. Random-CV and Time-Ordered CV RFECV
    tr_df = df_shared[df_shared["_h_year"] <= CUTOFF_YEAR].copy()
    X_tr = tr_df[feats].to_numpy(dtype=np.float32)
    y_tr = np.array([fam_to_idx[f] for f in tr_df["MalFamily"]], dtype=np.int32)
    X_te = te_df[feats].to_numpy(dtype=np.float32)
    y_te = np.array([fam_to_idx[f] for f in te_df["MalFamily"]], dtype=np.int32)
    present = np.unique(y_te).astype(np.int32)

    lines.append("\n=== ALL-172 NO-RFECV (SEEDS 42-51) VS RANDOM-CV VS TIME-ORDERED CV ===")
    all172_rows = []
    for seed in SEEDS:
        t0 = time.perf_counter()
        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
        yp = et.predict(X_te)
        m = eval_split(y_te, yp, sms_idx, present, n_classes)
        all172_rows.append({"seed": seed, "n_features": 172, **m})
        print(f"all172 seed={seed} acc={m['acc']:.2f}% excl_sms={m['acc_excl_smsreg']:.2f}% mf1={m['mf1']:.2f}% sms={m['sms_correct']}/{m['sms_total']} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_172 = pd.DataFrame(all172_rows)
    lines.append("All-172 (no RFECV) across all 10 seeds [42..51]:")
    lines.append(df_172.to_string(index=False))
    lines.append(
        f"10-seed summary (All-172): acc={df_172['acc'].mean():.2f}+/-{df_172['acc'].std(ddof=1):.2f}%, "
        f"excl_sms={df_172['acc_excl_smsreg'].mean():.2f}+/-{df_172['acc_excl_smsreg'].std(ddof=1):.2f}%, "
        f"mf1={df_172['mf1'].mean():.2f}+/-{df_172['mf1'].std(ddof=1):.2f}%"
    )

    rfecv_42 = fit_rfecv_only(X_tr, y_tr, 42)
    et_r42 = ExtraTreesClassifier(n_estimators=18, random_state=42, n_jobs=-1).fit(X_tr[:, rfecv_42.support_], y_tr)
    yp_r42 = et_r42.predict(X_te[:, rfecv_42.support_])
    m_r42 = eval_split(y_te, yp_r42, sms_idx, present, n_classes)
    lines.append(f"\nSeed 42 Random-CV RFECV (n_features={rfecv_42.n_features_}): {m_r42}")

    cv_splits = get_expanding_temporal_splits(tr_df["_h_year"].to_numpy())
    to_rows = []
    for seed in [42, 43, 44, 45, 46]:
        t0 = time.perf_counter()
        rf_t = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)
        rfecv_to = RFECV(estimator=rf_t, step=5, cv=cv_splits, scoring="accuracy", n_jobs=1)
        rfecv_to.fit(X_tr, y_tr)
        et_to = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1).fit(X_tr[:, rfecv_to.support_], y_tr)
        yp_to = et_to.predict(X_te[:, rfecv_to.support_])
        m = eval_split(y_te, yp_to, sms_idx, present, n_classes)
        dt = time.perf_counter() - t0
        to_rows.append({"seed": seed, "n_features": int(rfecv_to.n_features_), "best_cv_pct": round(100 * rfecv_to.cv_results_["mean_test_score"].max(), 2), **m})
        print(f"time_ordered seed={seed} n_sel={rfecv_to.n_features_} acc={m['acc']:.2f}% excl_sms={m['acc_excl_smsreg']:.2f}% mf1={m['mf1']:.2f}% sms={m['sms_correct']}/{m['sms_total']} ({dt:.1f}s)", flush=True)

    df_to = pd.DataFrame(to_rows)
    lines.append("\nTime-ordered expanding CV RFECV (seeds 42-46):")
    lines.append(df_to.to_string(index=False))
    if not args.no_timing_diff:
        lines.append(f"\nElapsed: {time.perf_counter() - t_start:.1f}s")

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    out_txt = "\n".join(lines) + "\n"
    (DIAG_DIR / "cv_and_june15_audit.txt").write_text(out_txt, encoding="utf-8")
    print("\nSaved results/diagnostics/cv_and_june15_audit.txt")


if __name__ == "__main__":
    main()

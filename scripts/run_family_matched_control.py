"""Family-matched shuffle control unified with the main 10-seed protocol.

Holds every family's chronological (n_train, n_test) counts identical to the
<=2016 train / >2016 test split and permutes only which rows of each family land
on each side. Uses the exact same dataset cleaning, 66-family dedup (dropping
FakeNotify <3 rows), 10 seeds [42..51], RFECV + ExtraTrees(18), Kappa, present-
family Macro-F1, and fixed row & HighestModDate-clustered 95% CIs (B=1000) as
scripts/run_all.py.

Arms (plus excl_SMSreg sub-evaluations on the same fitted predictions):
  temporal              chronological split (67 families, 38 test families)
  shuffled              family-matched shuffle of the same rows (67 fams, 38 test)
  dedup_temporal        chronological split after (vec, family) dedup (66 fams, 35 test)
  dedup_shuffled        family-matched shuffle of the deduplicated rows (66 fams, 35 test)

Outputs:
  results/family_matched_control_runs.csv
  results/family_matched_control_summary.csv
  results/family_matched_control_gaps.csv
  results/family_matched_control_per_family.csv

Usage:
    .venv/Scripts/python.exe scripts/run_family_matched_control.py
"""

import time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier

from run_all import (
    BOOT_SEED,
    CUTOFF_YEAR,
    N_BOOT,
    RESULTS_DIR,
    SEEDS,
    bootstrap_from_weights,
    build_row_boot_weights,
    build_shared_date_cluster_mult,
    point_metrics,
)
from run_temporal_suite import (
    apply_cutoff_filter,
    load_clean_base,
    make_dedup_dataset,
    row_bytes_keys,
)
from run_all import fit_rfecv_only


def matched_shuffle(y: np.ndarray, is_train: np.ndarray, seed: int) -> np.ndarray:
    """Permute train/test membership within each family (counts unchanged)."""
    rng = np.random.default_rng(seed)
    out = is_train.copy()
    for fam in np.unique(y):
        idx = np.flatnonzero(y == fam)
        out[idx] = rng.permutation(is_train[idx])
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    df_base, feats = load_clean_base()
    df_shared, fams_full = apply_cutoff_filter(df_base, CUTOFF_YEAR)
    df_dedup, fams_dedup, _ = make_dedup_dataset(df_shared, feats, CUTOFF_YEAR)
    print(
        f"sklearn={sklearn.__version__} | full: rows={len(df_shared)} fams={len(fams_full)} | "
        f"dedup: rows={len(df_dedup)} fams={len(fams_dedup)} | seeds={SEEDS}",
        flush=True,
    )

    run_rows: list[dict] = []
    per_family_rows: list[dict] = []
    summary_rows: list[dict] = []
    gap_rows: list[dict] = []

    configs = [
        ("", df_shared, fams_full, BOOT_SEED + 888),
        ("dedup_", df_dedup, fams_dedup, BOOT_SEED + 999),
    ]

    for prefix, data, fams, boot_seed in configs:
        fam_to_idx = {f: i for i, f in enumerate(fams)}
        n_classes = len(fams)
        sms_idx = fam_to_idx["SMSreg"]
        X = data[feats].to_numpy(dtype=np.float32)
        y = np.array([fam_to_idx[f] for f in data["MalFamily"]], dtype=np.int32)
        keys = np.array(row_bytes_keys(X), dtype=object)
        temporal_mask = (data["_h_year"] <= CUTOFF_YEAR).to_numpy()

        shared_date_mult, shared_date_inv, _ = build_shared_date_cluster_mult(
            data["_h_str"].to_numpy(), boot_seed
        )

        # Store per-arm bootstrap replicate arrays [10 seeds x (B, 4)] for full and excl_SMSreg
        arm_names = [prefix + "temporal", prefix + "shuffled"]
        boot_store = {
            scope: {an: {"row": [], "date": []} for an in arm_names}
            for scope in ("all", "excl_SMSreg")
        }
        pts_store = {
            scope: {an: [] for an in arm_names}
            for scope in ("all", "excl_SMSreg")
        }
        extra_store = {
            an: {
                "n_train": [], "n_test": [], "n_present_fams": [], "n_unique_dates": [],
                "n_features": [], "seen_pct": [], "acc_seen": [], "acc_unseen": [],
            }
            for an in arm_names
        }

        for s_i, seed in enumerate(SEEDS):
            for base_arm in ("temporal", "shuffled"):
                an = prefix + base_arm
                tr = temporal_mask if base_arm == "temporal" else matched_shuffle(y, temporal_mask, seed)
                te = ~tr
                te_idx = np.flatnonzero(te)
                for fam_i in range(n_classes):
                    assert (y[tr] == fam_i).sum() == (y[temporal_mask] == fam_i).sum()

                t0 = time.perf_counter()
                rfecv = fit_rfecv_only(X[tr], y[tr], seed)
                sel = rfecv.support_
                et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)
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

                seen_set = set(keys[tr])
                seen = np.array([k in seen_set for k in keys[te]], dtype=bool)
                seen_pct = 100.0 * float(seen.mean())
                acc_seen = 100.0 * float((yt[seen] == pred[seen]).mean()) if seen.any() else float("nan")
                acc_unseen = 100.0 * float((yt[~seen] == pred[~seen]).mean()) if (~seen).any() else float("nan")
                n_dates = int(data["_h_str"].iloc[te_idx].nunique())

                run_rows.append({
                    "arm": an,
                    "seed": seed,
                    "n_train": int(tr.sum()),
                    "n_test": int(te.sum()),
                    "n_present_fams": int(len(present)),
                    "n_unique_dates": n_dates,
                    "n_features": int(rfecv.n_features_),
                    "acc": round(acc, 4),
                    "kappa": round(kap, 4),
                    "wf1": round(wf1, 4),
                    "mf1_present": round(mf1, 4),
                    "acc_excl_smsreg": round(acc_ns, 4),
                    "kappa_excl_smsreg": round(kap_ns, 4),
                    "mf1_excl_smsreg": round(mf1_ns, 4),
                    "seen_pct": round(seen_pct, 4),
                    "acc_seen": round(acc_seen, 4) if not np.isnan(acc_seen) else np.nan,
                    "acc_unseen": round(acc_unseen, 4) if not np.isnan(acc_unseen) else np.nan,
                })

                pts_store["all"][an].append((acc, kap, wf1, mf1))
                pts_store["excl_SMSreg"][an].append((acc_ns, kap_ns, wf1_ns, mf1_ns))
                extra_store[an]["n_train"].append(int(tr.sum()))
                extra_store[an]["n_test"].append(int(te.sum()))
                extra_store[an]["n_present_fams"].append(int(len(present)))
                extra_store[an]["n_unique_dates"].append(n_dates)
                extra_store[an]["n_features"].append(int(rfecv.n_features_))
                extra_store[an]["seen_pct"].append(seen_pct)
                extra_store[an]["acc_seen"].append(acc_seen)
                extra_store[an]["acc_unseen"].append(acc_unseen)

                # Row & Date-clustered bootstrap using fixed run_all.bootstrap_from_weights
                # Use shared row seed per base_arm when test indices are identical (temporal),
                # or per (arm, seed) for shuffled.
                row_seed = boot_seed + (1000 if base_arm == "temporal" else 2000 + seed)
                rbw = build_row_boot_weights(len(yt), row_seed)
                dbw = shared_date_mult[:, shared_date_inv[te_idx]]
                bo_all, _, _ = bootstrap_from_weights(yt, {"ET18": pred}, n_classes, present, rbw, train_maj)
                dbo_all, _, _ = bootstrap_from_weights(yt, {"ET18": pred}, n_classes, present, dbw, train_maj)
                boot_store["all"][an]["row"].append(bo_all["ET18"])
                boot_store["all"][an]["date"].append(dbo_all["ET18"])

                rbw_ns = build_row_boot_weights(len(yt_ns), row_seed + 500)
                dbw_ns = shared_date_mult[:, shared_date_inv[te_idx[no_sms]]]
                bo_ns, _, _ = bootstrap_from_weights(yt_ns, {"ET18": pred_ns}, n_classes, pres_ns, rbw_ns, train_maj)
                dbo_ns, _, _ = bootstrap_from_weights(yt_ns, {"ET18": pred_ns}, n_classes, pres_ns, dbw_ns, train_maj)
                boot_store["excl_SMSreg"][an]["row"].append(bo_ns["ET18"])
                boot_store["excl_SMSreg"][an]["date"].append(dbo_ns["ET18"])

                for fam_i in present:
                    m = yt == fam_i
                    per_family_rows.append({
                        "arm": an,
                        "seed": seed,
                        "family": fams[fam_i],
                        "n_train": int((y[tr] == fam_i).sum()),
                        "n_test": int(m.sum()),
                        "recall": 100.0 * float((pred[m] == fam_i).mean()),
                    })

                pd.DataFrame(run_rows).to_csv(RESULTS_DIR / "family_matched_control_runs.csv", index=False)
                print(
                    f"{an:16s} seed={seed} acc={acc:.2f}% kap={kap:.2f}% mf1={mf1:.2f}% "
                    f"excl_sms={acc_ns:.2f}% ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        # Summarize arms & gaps
        for scope in ("all", "excl_SMSreg"):
            for an in arm_names:
                pts = pts_store[scope][an]
                rb_avg = np.mean(boot_store[scope][an]["row"], axis=0)
                db_avg = np.mean(boot_store[scope][an]["date"], axis=0)
                r_lo, r_hi = np.percentile(rb_avg, 2.5, axis=0), np.percentile(rb_avg, 97.5, axis=0)
                d_lo, d_hi = np.percentile(db_avg, 2.5, axis=0), np.percentile(db_avg, 97.5, axis=0)
                ex = extra_store[an]
                summary_rows.append({
                    "arm": an,
                    "scope": scope,
                    "n_train": int(round(float(np.mean(ex["n_train"])))),
                    "n_test": int(round(float(np.mean(ex["n_test"])))),
                    "n_present_fams": int(round(float(np.mean(ex["n_present_fams"])))) - (1 if scope == "excl_SMSreg" else 0),
                    "n_unique_dates_mean": round(float(np.mean(ex["n_unique_dates"])), 1),
                    "n_features_mean": round(float(np.mean(ex["n_features"])), 2),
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
                    "seen_pct_mean": round(float(np.mean(ex["seen_pct"])), 4) if scope == "all" else np.nan,
                    "acc_seen_mean": round(float(np.nanmean(ex["acc_seen"])), 4) if scope == "all" else np.nan,
                    "acc_unseen_mean": round(float(np.nanmean(ex["acc_unseen"])), 4) if scope == "all" else np.nan,
                })

            # Paired date-clustered gap CI (shuffled - temporal) via shared_date_mult
            t_name, s_name = arm_names[0], arm_names[1]
            t_pts = np.array(pts_store[scope][t_name])
            s_pts = np.array(pts_store[scope][s_name])
            gap_pts = s_pts - t_pts
            gap_db = np.mean(boot_store[scope][s_name]["date"], axis=0) - np.mean(boot_store[scope][t_name]["date"], axis=0)
            g_lo, g_hi = np.percentile(gap_db, 2.5, axis=0), np.percentile(gap_db, 97.5, axis=0)
            gap_rows.append({
                "comparison": f"{s_name}_minus_{t_name}",
                "scope": scope,
                "acc_gap_mean": round(float(gap_pts[:, 0].mean()), 4),
                "acc_gap_seed_std": round(float(gap_pts[:, 0].std(ddof=1)), 4),
                "acc_gap_date_ci_lo": round(float(g_lo[0]), 4),
                "acc_gap_date_ci_hi": round(float(g_hi[0]), 4),
                "kappa_gap_mean": round(float(gap_pts[:, 1].mean()), 4),
                "kappa_gap_seed_std": round(float(gap_pts[:, 1].std(ddof=1)), 4),
                "kappa_gap_date_ci_lo": round(float(g_lo[1]), 4),
                "kappa_gap_date_ci_hi": round(float(g_hi[1]), 4),
                "mf1_gap_mean": round(float(gap_pts[:, 3].mean()), 4),
                "mf1_gap_seed_std": round(float(gap_pts[:, 3].std(ddof=1)), 4),
                "mf1_gap_date_ci_lo": round(float(g_lo[3]), 4),
                "mf1_gap_date_ci_hi": round(float(g_hi[3]), 4),
            })

    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "family_matched_control_summary.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(RESULTS_DIR / "family_matched_control_gaps.csv", index=False)
    pf = pd.DataFrame(per_family_rows).groupby(["arm", "family", "n_train", "n_test"], as_index=False)["recall"].mean()
    pf.round(2).to_csv(RESULTS_DIR / "family_matched_control_per_family.csv", index=False)

    print(f"\nCompleted unified family-matched control in {time.perf_counter() - t_total:.1f}s")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("\nGaps:")
    print(pd.DataFrame(gap_rows).to_string(index=False))


if __name__ == "__main__":
    main()

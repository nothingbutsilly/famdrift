"""Temporal drift, lookup-only baseline, (vector, label) dedup, and sensitivity suite.

Runs for a chosen training cutoff year (--cutoff 2016 primary, or --cutoff 2015 sensitivity):
1. Shared filtered dataset (real_malware_v1.csv) + family set (>=20 samples in <=cutoff).
2. Stratified 70/30 random baseline (5 seeds): RFECV + ExtraTrees(18) AND Lookup-only baseline,
   including window-matched Macro-F1 for apples-to-apples comparison with temporal windows.
3. Chronological temporal split (train <= cutoff, per-window test > cutoff with 2019-2020 merged;
   5 seeds for RFECV + ExtraTrees(18)) + Lookup-only baseline + '6/15/2018' sensitivity check.
4. Dedup variant: collapse identical (172-feature vector, MalFamily) keeping earliest HighestModDate,
   drop families with <3 remaining rows (logged explicitly), and rerun both Random and Temporal.
5. Save Seed 42 RFECV CV-score curve to results/rfecv_curve_seed42.txt (for cutoff 2016).

Usage:
    .venv/Scripts/python.exe scripts/run_temporal_suite.py --cutoff 2016
    .venv/Scripts/python.exe scripts/run_temporal_suite.py --cutoff 2015
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time
import zipfile
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

BASE_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = BASE_DIR / "data" / "kronodroid" / "real_device" / "real_malware_v1.zip"
RESULTS_DIR = BASE_DIR / "results"

SEEDS = [42, 43, 44, 45, 46]

MANIFEST_NULL_CHECK_COLS = [
    "Activities", "NrIntServices", "NrIntServicesActions",
    "NrIntActivities", "NrIntActivitiesActions",
    "NrIntReceivers", "NrIntReceiversActions",
    "TotalIntentFilters", "NrServices",
]

NUMERIC_MAPPED_COLS = [
    "Activities", "NrServices", "NrIntReceivers",
    "TotalIntentFilters", "total_perm", "nr_custom",
]

GENERIC_FAMILIES = {"Malap", "Agent", "FakeApp", "FakeInst"}


def load_clean_base() -> tuple[pd.DataFrame, list[str]]:
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False)

    cols = list(df.columns)
    perm_cols = cols[cols.index("ACCEPT_HANDOVER") : cols.index("WRITE_VOICEMAIL") + 1]
    feature_cols = NUMERIC_MAPPED_COLS + perm_cols
    assert len(perm_cols) == 166
    assert len(feature_cols) == 172

    df = df[df["MalFamily"].notna()].copy()
    df = df[df[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)].copy()
    raw_h = df["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    valid = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)
    df = df[valid].copy()
    df["_h_date"] = parsed_h[valid]
    df["_h_year"] = parsed_h[valid].dt.year.astype(int)
    df["_h_str"] = raw_h[valid]
    df = df[df["_h_str"] != "2/29/2008"].copy()
    df["_h_window"] = np.where(df["_h_year"].isin([2019, 2020]), "2019-2020", df["_h_year"].astype(str))
    return df, feature_cols


def apply_cutoff_filter(df_base: pd.DataFrame, cutoff_year: int) -> tuple[pd.DataFrame, list[str]]:
    vc_train = df_base[df_base["_h_year"] <= cutoff_year]["MalFamily"].value_counts()
    kept_families = sorted(vc_train[vc_train >= 20].index.tolist())
    df_out = df_base[df_base["MalFamily"].isin(kept_families)].copy().reset_index(drop=True)
    return df_out, kept_families


def row_bytes_keys(arr: np.ndarray) -> list[bytes]:
    return [row.tobytes() for row in np.ascontiguousarray(arr)]


def fit_lookup_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact-vector lookup table from training data and predict on test data.

    Returns:
        y_pred_lookup: predicted labels (modal train label on exact match, else train majority)
        is_seen: boolean mask of test rows whose exact vector exists in train
        modal_agree: boolean mask (among all test rows, True if seen and y_te == modal)
        label_counts_by_key: mapping for inspecting train-label collisions
    """
    tr_keys = row_bytes_keys(X_tr)
    te_keys = row_bytes_keys(X_te)

    overall_counts = Counter(y_tr.tolist())
    global_majority = sorted(overall_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    counts_by_key: dict[bytes, Counter] = defaultdict(Counter)
    for k, lbl in zip(tr_keys, y_tr.tolist()):
        counts_by_key[k][lbl] += 1

    modal_by_key: dict[bytes, int] = {}
    for k, cnt in counts_by_key.items():
        # Break ties deterministically by overall training frequency, then label id
        modal_by_key[k] = sorted(
            cnt.items(),
            key=lambda kv: (-kv[1], -overall_counts[kv[0]], kv[0]),
        )[0][0]

    is_seen = np.array([k in modal_by_key for k in te_keys], dtype=bool)
    y_pred = np.array(
        [modal_by_key[k] if seen else global_majority for k, seen in zip(te_keys, is_seen)],
        dtype=y_tr.dtype,
    )
    return y_pred, is_seen, te_keys, counts_by_key


def eval_window_metrics(
    y_true: np.ndarray,
    y_pred_et: np.ndarray,
    y_pred_lk: np.ndarray,
    is_seen_172: np.ndarray,
    is_seen_sel: np.ndarray,
    present_labels: np.ndarray,
    nongeneric_present_labels: np.ndarray,
) -> dict[str, float]:
    n = len(y_true)
    n_seen_172 = int(is_seen_172.sum())
    n_unseen_172 = n - n_seen_172
    n_seen_sel = int(is_seen_sel.sum())

    et_acc = float(accuracy_score(y_true, y_pred_et))
    et_kappa = float(cohen_kappa_score(y_true, y_pred_et))
    et_wf1 = float(f1_score(y_true, y_pred_et, average="weighted", zero_division=0))
    et_mf1_present = float(f1_score(y_true, y_pred_et, labels=present_labels, average="macro", zero_division=0))
    et_mf1_nongeneric = (
        float(f1_score(y_true, y_pred_et, labels=nongeneric_present_labels, average="macro", zero_division=0))
        if len(nongeneric_present_labels) > 0
        else float("nan")
    )

    et_acc_seen_172 = float(accuracy_score(y_true[is_seen_172], y_pred_et[is_seen_172])) if n_seen_172 > 0 else float("nan")
    et_acc_unseen_172 = float(accuracy_score(y_true[~is_seen_172], y_pred_et[~is_seen_172])) if n_unseen_172 > 0 else float("nan")

    lk_acc = float(accuracy_score(y_true, y_pred_lk))
    lk_acc_seen = float(accuracy_score(y_true[is_seen_172], y_pred_lk[is_seen_172])) if n_seen_172 > 0 else float("nan")
    lk_acc_unseen = float(accuracy_score(y_true[~is_seen_172], y_pred_lk[~is_seen_172])) if n_unseen_172 > 0 else float("nan")

    return {
        "n_rows": float(n),
        "n_fams": float(len(present_labels)),
        "seen_172_pct": 100.0 * n_seen_172 / n,
        "seen_sel_pct": 100.0 * n_seen_sel / n,
        "et_acc": 100.0 * et_acc,
        "et_kappa": 100.0 * et_kappa,
        "et_wf1": 100.0 * et_wf1,
        "et_mf1_present": 100.0 * et_mf1_present,
        "et_mf1_nongeneric": 100.0 * et_mf1_nongeneric,
        "et_acc_seen172": 100.0 * et_acc_seen_172,
        "et_acc_unseen172": 100.0 * et_acc_unseen_172,
        "lk_acc": 100.0 * lk_acc,
        "lk_acc_seen172": 100.0 * lk_acc_seen,
        "lk_acc_unseen172": 100.0 * lk_acc_unseen,
    }


def fmt_ms(vals: list[float]) -> str:
    arr = np.array(vals, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return "nan"
    return f"{valid.mean():.2f} +/- {valid.std(ddof=1):.2f}" if len(valid) > 1 else f"{valid[0]:.2f}"


def fit_rfecv_et(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> tuple[RFECV, ExtraTreesClassifier]:
    rf = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    rfecv = RFECV(estimator=rf, step=5, cv=cv, scoring="accuracy", n_jobs=1)
    rfecv.fit(X_tr, y_tr)
    sel_mask = rfecv.support_
    et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)
    et.fit(X_tr[:, sel_mask], y_tr)
    return rfecv, et


def save_rfecv_curve(rfecv: RFECV, label: str, out_lines: list[str]) -> None:
    out_lines.append(f"=== RFECV CV-SCORE CURVE (Seed 42: {label}) ===")
    out_lines.append(f"Selected n_features = {rfecv.n_features_}")
    n_feats = rfecv.cv_results_["n_features"]
    mean_s = rfecv.cv_results_["mean_test_score"]
    std_s = rfecv.cv_results_["std_test_score"]
    out_lines.append("n_features | mean_cv_acc | std_cv_acc")
    for nf, ms, ss in zip(n_feats, mean_s, std_s):
        out_lines.append(f"{int(nf):10d} | {ms:11.6f} | {ss:10.6f}")
    out_lines.append("")


def run_random_block(
    tag: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    kept_families: list[str],
    window_family_map: dict[str, list[int]],
    curve_lines: list[str] | None = None,
) -> list[str]:
    X = df[feature_cols].to_numpy(dtype=np.float32)
    fam_to_idx = {f: i for i, f in enumerate(kept_families)}
    y = np.array([fam_to_idx[f] for f in df["MalFamily"]], dtype=np.int32)
    all_labels = np.arange(len(kept_families))
    nongeneric_all = np.array([i for i, f in enumerate(kept_families) if f not in GENERIC_FAMILIES], dtype=np.int32)

    lines = [f"=== RANDOM 70/30 STRATIFIED BASELINE: {tag} (n={len(df)}, families={len(kept_families)}) ==="]
    metrics_list: list[dict[str, float]] = []
    matched_mf1: dict[str, list[float]] = {w: [] for w in window_family_map}
    n_sel_list: list[int] = []

    for seed in SEEDS:
        t0 = time.perf_counter()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, te_idx = next(sss.split(X, y))
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        rfecv, et = fit_rfecv_et(X_tr, y_tr, seed)
        sel = rfecv.support_
        n_sel = int(sel.sum())
        n_sel_list.append(n_sel)
        if curve_lines is not None and seed == 42:
            save_rfecv_curve(rfecv, tag, curve_lines)

        y_pred_et = et.predict(X_te[:, sel])
        y_pred_lk, is_seen_172, _, _ = fit_lookup_predict(X_tr, y_tr, X_te)
        _, is_seen_sel, _, _ = fit_lookup_predict(X_tr[:, sel], y_tr, X_te[:, sel])

        m = eval_window_metrics(y_te, y_pred_et, y_pred_lk, is_seen_172, is_seen_sel, all_labels, nongeneric_all)
        metrics_list.append(m)

        for wname, lbls in window_family_map.items():
            mf1_w = float(f1_score(y_te, y_pred_et, labels=lbls, average="macro", zero_division=0)) * 100.0
            matched_mf1[wname].append(mf1_w)

        dt = time.perf_counter() - t0
        lines.append(
            f"  [Seed {seed}] ({dt:.1f}s) n_sel={n_sel} | seen172={m['seen_172_pct']:.2f}% | "
            f"ET acc={m['et_acc']:.2f}% kappa={m['et_kappa']:.2f}% wf1={m['et_wf1']:.2f}% "
            f"mf1={m['et_mf1_present']:.2f}% (seen={m['et_acc_seen172']:.2f}%, unseen={m['et_acc_unseen172']:.2f}%) | "
            f"Lookup acc={m['lk_acc']:.2f}% (seen={m['lk_acc_seen172']:.2f}%, unseen={m['lk_acc_unseen172']:.2f}%)"
        )

    lines.append(f"  [5-Seed Mean +/- Std] n_sel={fmt_ms(n_sel_list)}")
    lines.append(
        f"    ExtraTrees: acc={fmt_ms([m['et_acc'] for m in metrics_list])}% | "
        f"kappa={fmt_ms([m['et_kappa'] for m in metrics_list])}% | "
        f"wf1={fmt_ms([m['et_wf1'] for m in metrics_list])}% | "
        f"mf1_all({len(all_labels)})={fmt_ms([m['et_mf1_present'] for m in metrics_list])}% | "
        f"mf1_excl_gen({len(nongeneric_all)})={fmt_ms([m['et_mf1_nongeneric'] for m in metrics_list])}%"
    )
    lines.append(
        f"    Seen/Unseen (172-feat): seen_share={fmt_ms([m['seen_172_pct'] for m in metrics_list])}% | "
        f"seen_share_sel={fmt_ms([m['seen_sel_pct'] for m in metrics_list])}% | "
        f"ET_seen={fmt_ms([m['et_acc_seen172'] for m in metrics_list])}% | "
        f"ET_unseen={fmt_ms([m['et_acc_unseen172'] for m in metrics_list])}%"
    )
    lines.append(
        f"    Lookup-Only (172-feat): acc={fmt_ms([m['lk_acc'] for m in metrics_list])}% | "
        f"seen={fmt_ms([m['lk_acc_seen172'] for m in metrics_list])}% | "
        f"unseen={fmt_ms([m['lk_acc_unseen172'] for m in metrics_list])}%"
    )
    lines.append("    Random Macro-F1 matched to temporal window family sets:")
    for wname, vals in matched_mf1.items():
        lines.append(f"      on {wname} families ({len(window_family_map[wname])}): {fmt_ms(vals)}%")
    lines.append("")
    return lines


def run_temporal_block(
    tag: str,
    df: pd.DataFrame,
    cutoff_year: int,
    feature_cols: list[str],
    kept_families: list[str],
    curve_lines: list[str] | None = None,
) -> tuple[list[str], dict[str, list[int]]]:
    fam_to_idx = {f: i for i, f in enumerate(kept_families)}
    df = df.copy()
    df["_y"] = [fam_to_idx[f] for f in df["MalFamily"]]

    tr_df = df[df["_h_year"] <= cutoff_year]
    te_df = df[df["_h_year"] > cutoff_year]

    X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["_y"].to_numpy(dtype=np.int32)

    test_years = sorted(te_df["_h_window"].unique().tolist())
    windows: list[tuple[str, pd.DataFrame]] = [(w, te_df[te_df["_h_window"] == w]) for w in test_years]
    windows.append(("2018_excl_6_15_2018", te_df[(te_df["_h_window"] == "2018") & (te_df["_h_str"] != "6/15/2018")]))
    windows.append((f"POOLED_{cutoff_year+1}_2020", te_df))
    windows.append((f"POOLED_{cutoff_year+1}_2020_excl_6_15_2018", te_df[te_df["_h_str"] != "6/15/2018"]))

    window_family_map: dict[str, list[int]] = {}
    for wname, wdf in windows:
        window_family_map[wname] = sorted(wdf["_y"].unique().tolist())

    lines = [
        f"=== CHRONOLOGICAL TEMPORAL EVALUATION: {tag} (train<={cutoff_year}: n={len(tr_df)}, test>{cutoff_year}: n={len(te_df)}) ==="
    ]

    per_win_metrics: dict[str, list[dict[str, float]]] = {wname: [] for wname, _ in windows}
    n_sel_list: list[int] = []

    for seed in SEEDS:
        t0 = time.perf_counter()
        rfecv, et = fit_rfecv_et(X_tr, y_tr, seed)
        sel = rfecv.support_
        n_sel = int(sel.sum())
        n_sel_list.append(n_sel)
        if curve_lines is not None and seed == 42:
            save_rfecv_curve(rfecv, tag, curve_lines)

        dt = time.perf_counter() - t0
        lines.append(f"  [Seed {seed}] train fit elapsed={dt:.1f}s | n_sel={n_sel}/172")

        for wname, wdf in windows:
            X_w = wdf[feature_cols].to_numpy(dtype=np.float32)
            y_w = wdf["_y"].to_numpy(dtype=np.int32)
            present = np.array(window_family_map[wname], dtype=np.int32)
            nongeneric_present = np.array(
                [i for i in present if kept_families[i] not in GENERIC_FAMILIES], dtype=np.int32
            )

            y_pred_et = et.predict(X_w[:, sel])
            y_pred_lk, is_seen_172, _, _ = fit_lookup_predict(X_tr, y_tr, X_w)
            _, is_seen_sel, _, _ = fit_lookup_predict(X_tr[:, sel], y_tr, X_w[:, sel])

            m = eval_window_metrics(y_w, y_pred_et, y_pred_lk, is_seen_172, is_seen_sel, present, nongeneric_present)
            per_win_metrics[wname].append(m)

    lines.append(f"\n  [5-Seed Mean +/- Std Summary] n_sel={fmt_ms(n_sel_list)}")
    for wname, _ in windows:
        ml = per_win_metrics[wname]
        n_rows = int(ml[0]["n_rows"])
        n_fams = int(ml[0]["n_fams"])
        lines.append(
            f"  Window {wname:30s} (n={n_rows:4d}, fams={n_fams:2d}) | "
            f"seen172={ml[0]['seen_172_pct']:5.2f}% seenSel={fmt_ms([m['seen_sel_pct'] for m in ml])}% | "
            f"ET acc={fmt_ms([m['et_acc'] for m in ml])}% kappa={fmt_ms([m['et_kappa'] for m in ml])}% "
            f"wf1={fmt_ms([m['et_wf1'] for m in ml])}% mf1_present={fmt_ms([m['et_mf1_present'] for m in ml])}% "
            f"mf1_excl_gen={fmt_ms([m['et_mf1_nongeneric'] for m in ml])}% "
            f"(ET_seen={fmt_ms([m['et_acc_seen172'] for m in ml])}%, ET_unseen={fmt_ms([m['et_acc_unseen172'] for m in ml])}%) | "
            f"Lookup acc={ml[0]['lk_acc']:5.2f}% (seen={ml[0]['lk_acc_seen172']:5.2f}%, unseen={ml[0]['lk_acc_unseen172']:5.2f}%)"
        )
    lines.append("")
    return lines, window_family_map


def audit_date_6_15_2018(df_shared: pd.DataFrame, feature_cols: list[str], cutoff_year: int) -> list[str]:
    sub = df_shared[df_shared["_h_str"] == "6/15/2018"].copy()
    g_nuniq = sub.groupby(feature_cols)["MalFamily"].nunique()
    g_size = sub.groupby(feature_cols).size()
    conf_keys = g_nuniq[g_nuniq > 1].index
    conf_sub = sub.set_index(feature_cols).loc[conf_keys]
    lines = [
        f"=== SENSITIVITY AUDIT: '6/15/2018' WITHIN SHARED SET (cutoff<={cutoff_year}) ===",
        f"Rows on 6/15/2018: {len(sub)} / {int((df_shared['_h_year'] == 2018).sum())} in 2018 window ({100.0*len(sub)/max(1, int((df_shared['_h_year'] == 2018).sum())):.2f}%)",
        f"Unique 172-feature vectors: {len(g_nuniq)} | Multi-row vectors: {int((g_size > 1).sum())} | Vectors with conflicting labels: {len(conf_keys)} (spanning {len(conf_sub)} rows)",
        "Conflicting label groups on 6/15/2018:",
    ]
    for idx_val, grp in conf_sub.groupby(level=list(range(len(feature_cols)))):
        vc = grp["MalFamily"].value_counts().to_dict()
        lines.append(f"  rows={len(grp)} -> labels={vc}")
    lines.append("")
    return lines


def make_dedup_dataset(df: pd.DataFrame, feature_cols: list[str], cutoff_year: int) -> tuple[pd.DataFrame, list[str], list[str]]:
    df_sorted = df.sort_values("_h_date", kind="mergesort")
    dedup = df_sorted.drop_duplicates(subset=feature_cols + ["MalFamily"], keep="first").copy()
    vc_all = dedup["MalFamily"].value_counts()
    vc_tr = dedup[dedup["_h_year"] <= cutoff_year]["MalFamily"].value_counts()
    # Require >=3 samples overall and >=2 in train so StratifiedShuffleSplit(0.30) and StratifiedKFold(cv=3) stay valid
    drop_fams = sorted(set(vc_all[vc_all < 3].index.tolist()) | set(vc_tr[vc_tr < 2].index.tolist()))
    kept_fams = sorted([f for f in dedup["MalFamily"].unique() if f not in drop_fams])
    dedup_clean = dedup[dedup["MalFamily"].isin(kept_fams)].copy().reset_index(drop=True)
    notes = [
        f"=== DEDUP VARIANT PREP (cutoff<={cutoff_year}) ===",
        f"Before dedup: {len(df)} rows, {df['MalFamily'].nunique()} families.",
        f"After collapsing identical (172-feature vector, MalFamily) keeping earliest HighestModDate: {len(dedup)} rows.",
        f"Families dropped for <3 total or <2 train rows after dedup (required for StratifiedShuffleSplit/cv=3): "
        f"{ {f: int(vc_all.get(f, 0)) for f in drop_fams} }",
        f"Final dedup dataset: {len(dedup_clean)} rows, {len(kept_fams)} families "
        f"(train<={cutoff_year}: {int((dedup_clean['_h_year'] <= cutoff_year).sum())}, "
        f"test>{cutoff_year}: {int((dedup_clean['_h_year'] > cutoff_year).sum())}).",
        "",
    ]
    return dedup_clean, kept_fams, notes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=int, required=True, choices=[2015, 2016])
    args = parser.parse_args()
    cutoff = args.cutoff

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    df_base, feature_cols = load_clean_base()
    df_shared, kept_fams = apply_cutoff_filter(df_base, cutoff)

    label_tag = "PRIMARY" if cutoff == 2016 else "SENSITIVITY_CHECK"
    out_lines: list[str] = [
        f"=== {label_tag}: TRAIN <= {cutoff} | TEST > {cutoff} ===",
        f"Library versions: numpy={np.__version__}, pandas={pd.__version__}, scikit-learn={sklearn.__version__}",
        f"Shared filtered dataset: {len(df_shared)} rows, {len(kept_fams)} families (>=20 in <= {cutoff}), {len(feature_cols)} features",
        f"Seeds: {SEEDS}",
        "RFECV: RandomForestClassifier(n_estimators=50), StratifiedKFold(cv=3, shuffle=True), step=5, scoring='accuracy'",
        "Classifier: ExtraTreesClassifier(n_estimators=18)",
        "Lookup baseline: modal train label on exact 172-feature match (ties broken by train frequency, then label id); else train majority class.",
        "Window Macro-F1 definition: f1_score(y_true_w, y_pred_w, labels=present_fams_in_w, average='macro', zero_division=0).",
        "",
    ]

    curve_lines: list[str] | None = [] if cutoff == 2016 else None

    out_lines.extend(audit_date_6_15_2018(df_shared, feature_cols, cutoff))

    # Temporal (full shared)
    temp_lines, win_fam_map = run_temporal_block(
        f"{label_tag}_TEMPORAL_cutoff_{cutoff}", df_shared, cutoff, feature_cols, kept_fams, curve_lines=curve_lines
    )
    out_lines.extend(temp_lines)

    # Random 70/30 (full shared, plus window-matched macro-F1)
    rand_lines = run_random_block(
        f"{label_tag}_RANDOM_cutoff_{cutoff}", df_shared, feature_cols, kept_fams, win_fam_map, curve_lines=curve_lines
    )
    out_lines.extend(rand_lines)

    # Dedup variant
    df_dedup, kept_fams_dedup, dedup_notes = make_dedup_dataset(df_shared, feature_cols, cutoff)
    out_lines.extend(dedup_notes)

    temp_dedup_lines, win_fam_map_dedup = run_temporal_block(
        f"{label_tag}_DEDUP_cutoff_{cutoff}", df_dedup, cutoff, feature_cols, kept_fams_dedup, curve_lines=None
    )
    out_lines.extend(temp_dedup_lines)

    rand_dedup_lines = run_random_block(
        f"{label_tag}_DEDUP_cutoff_{cutoff}", df_dedup, feature_cols, kept_fams_dedup, win_fam_map_dedup, curve_lines=None
    )
    out_lines.extend(rand_dedup_lines)

    out_lines.append(f"Total elapsed for cutoff<={cutoff}: {time.perf_counter() - t_all:.1f}s")

    out_file = RESULTS_DIR / f"temporal_suite_cutoff_{cutoff}.txt"
    out_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    if curve_lines is not None:
        (RESULTS_DIR / "rfecv_curve_seed42.txt").write_text("\n".join(curve_lines) + "\n", encoding="utf-8")

    print(f"Wrote {out_file} in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()

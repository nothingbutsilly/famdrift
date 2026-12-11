"""Random 70/30 stratified baseline (5 seeds) on the shared KronoDroid real_device_malware set.

Deviation logged from MAPFam (Kumar et al., IEEE SIN 2021):
- KronoDroid provides 172 mapped static features (6 numeric + 166 binary permissions;
  no API-package features).
- Paper does not specify RFECV cv folds or RandomForest hyperparameters.
- Based on our n=2500 subsample timing probe (step=1: 98.46s vs step=5: 21.12s),
  we use RFECV(RandomForest(n_estimators=50), cv=3, step=5, scoring='accuracy')
  instead of step=1 to keep 5-seed execution tractable on 26,903 training rows.

Outputs:
- results/random_baseline.txt
- results/per_family_baseline.txt
"""

from collections import Counter, defaultdict
from pathlib import Path
import time
import zipfile
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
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


def load_shared_filtered_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False)

    cols = list(df.columns)
    perm_cols = cols[cols.index("ACCEPT_HANDOVER") : cols.index("WRITE_VOICEMAIL") + 1]
    feature_cols = NUMERIC_MAPPED_COLS + perm_cols
    assert len(perm_cols) == 166
    assert len(feature_cols) == 172

    # Step 1 exact filter cascade
    df = df[df["MalFamily"].notna()].copy()
    df = df[df[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)].copy()
    raw_h = df["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    valid_date = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)
    df = df[valid_date].copy()
    df["_h_year"] = parsed_h[valid_date].dt.year.astype(int)
    df["_h_str"] = raw_h[valid_date]
    df = df[df["_h_str"] != "2/29/2008"].copy()

    vc_train = df[df["_h_year"] <= 2016]["MalFamily"].value_counts()
    kept_families = sorted(vc_train[vc_train >= 20].index.tolist())
    df = df[df["MalFamily"].isin(kept_families)].copy()
    return df, feature_cols, kept_families


def row_bytes_keys(arr: np.ndarray) -> list[bytes]:
    contiguous = np.ascontiguousarray(arr)
    return [row.tobytes() for row in contiguous]


def duplicate_audit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    tr_keys = row_bytes_keys(X_tr)
    te_keys = row_bytes_keys(X_te)

    label_counts_by_key: dict[bytes, Counter] = defaultdict(Counter)
    for k, lbl in zip(tr_keys, y_tr):
        label_counts_by_key[k][lbl] += 1

    modal_label_by_key = {k: cnt.most_common(1)[0][0] for k, cnt in label_counts_by_key.items()}

    is_dup = np.array([k in label_counts_by_key for k in te_keys], dtype=bool)
    n_te = len(y_te)
    n_dup = int(is_dup.sum())
    n_nondup = n_te - n_dup

    dup_idx = np.where(is_dup)[0]
    modal_agree = sum(1 for i in dup_idx if y_te[i] == modal_label_by_key[te_keys[i]])
    any_agree = sum(1 for i in dup_idx if y_te[i] in label_counts_by_key[te_keys[i]])

    acc_dup = float(accuracy_score(y_te[is_dup], y_pred[is_dup])) if n_dup > 0 else float("nan")
    acc_nondup = float(accuracy_score(y_te[~is_dup], y_pred[~is_dup])) if n_nondup > 0 else float("nan")

    return {
        "n_test": n_te,
        "n_dup": n_dup,
        "dup_share_pct": 100.0 * n_dup / n_te,
        "modal_label_agree_pct": 100.0 * modal_agree / n_dup if n_dup > 0 else float("nan"),
        "any_label_agree_pct": 100.0 * any_agree / n_dup if n_dup > 0 else float("nan"),
        "acc_dup_pct": 100.0 * acc_dup,
        "acc_nondup_pct": 100.0 * acc_nondup,
    }


def fmt_mean_std(vals: list[float], suffix: str = "") -> str:
    arr = np.array(vals, dtype=float)
    return f"{arr.mean():.4f} +/- {arr.std(ddof=1):.4f}{suffix}"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    df, feature_cols, kept_families = load_shared_filtered_dataset()

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["MalFamily"].to_numpy()
    fam_to_idx = {f: i for i, f in enumerate(kept_families)}
    y_idx = np.array([fam_to_idx[f] for f in y], dtype=np.int32)
    nongeneric_mask = np.array([f not in GENERIC_FAMILIES for f in kept_families], dtype=bool)

    lines: list[str] = []
    lines.append("=== ENVIRONMENT & CONFIGURATION ===")
    lines.append(f"numpy={np.__version__}, pandas={pd.__version__}, scikit-learn={sklearn.__version__}")
    lines.append(f"Dataset: real_malware_v1.csv shared filtered set = {len(df)} rows, {len(kept_families)} families, {len(feature_cols)} features")
    lines.append(f"Seeds: {SEEDS}")
    lines.append("Split: Stratified 70/30 (train=70%, test=30%)")
    lines.append("RFECV: RandomForestClassifier(n_estimators=50), StratifiedKFold(cv=3, shuffle=True), step=5, scoring='accuracy'")
    lines.append("Deviation note: step=5 and cv=3, n_estimators=50 used instead of step=1 (paper omits cv/n_estimators; subsample timing showed step=1 is ~4.7x slower).")
    lines.append("Classifier: ExtraTreesClassifier(n_estimators=18)")
    lines.append("")

    seed_metrics: list[dict[str, float]] = []
    dup_172_list: list[dict[str, float]] = []
    dup_sel_list: list[dict[str, float]] = []

    n_fams = len(kept_families)
    per_fam_recall = np.zeros((len(SEEDS), n_fams), dtype=float)
    per_fam_prec = np.zeros((len(SEEDS), n_fams), dtype=float)
    per_fam_f1 = np.zeros((len(SEEDS), n_fams), dtype=float)
    per_fam_support = np.zeros((len(SEEDS), n_fams), dtype=int)

    selected_feature_counts = Counter()

    for s_i, seed in enumerate(SEEDS):
        t_seed = time.perf_counter()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, te_idx = next(sss.split(X, y_idx))
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y_idx[tr_idx], y_idx[te_idx]

        rf = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        rfecv = RFECV(estimator=rf, step=5, cv=cv, scoring="accuracy", n_jobs=1)
        rfecv.fit(X_tr, y_tr)

        sel_mask = rfecv.support_
        n_sel = int(sel_mask.sum())
        sel_cols = [c for c, keep in zip(feature_cols, sel_mask) if keep]
        for c in sel_cols:
            selected_feature_counts[c] += 1

        X_tr_sel = X_tr[:, sel_mask]
        X_te_sel = X_te[:, sel_mask]

        et = ExtraTreesClassifier(n_estimators=18, random_state=seed, n_jobs=-1)
        et.fit(X_tr_sel, y_tr)
        y_pred = et.predict(X_te_sel)

        acc = float(accuracy_score(y_te, y_pred))
        kappa = float(cohen_kappa_score(y_te, y_pred))
        macro_f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_te, y_pred, average="weighted", zero_division=0))

        prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            y_te, y_pred, labels=np.arange(n_fams), zero_division=0
        )
        macro_f1_nongeneric = float(f1_arr[nongeneric_mask].mean())

        per_fam_prec[s_i] = prec_arr
        per_fam_recall[s_i] = rec_arr
        per_fam_f1[s_i] = f1_arr
        per_fam_support[s_i] = sup_arr

        dup_172 = duplicate_audit(X_tr, y_tr, X_te, y_te, y_pred)
        dup_sel = duplicate_audit(X_tr_sel, y_tr, X_te_sel, y_te, y_pred)
        dup_172_list.append(dup_172)
        dup_sel_list.append(dup_sel)

        elapsed = time.perf_counter() - t_seed
        rec_row = {
            "seed": seed,
            "n_selected": n_sel,
            "best_rfecv_cv_acc": float(rfecv.cv_results_["mean_test_score"].max()),
            "accuracy": acc,
            "kappa": kappa,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_f1_excl_generic": macro_f1_nongeneric,
            "elapsed_sec": elapsed,
        }
        seed_metrics.append(rec_row)

        lines.append(
            f"[Seed {seed}] elapsed={elapsed:.1f}s | n_sel={n_sel}/172 | "
            f"acc={acc*100:.2f}% | kappa={kappa*100:.2f}% | "
            f"macro_f1={macro_f1*100:.2f}% | weighted_f1={weighted_f1*100:.2f}% | "
            f"macro_f1_excl_generic={macro_f1_nongeneric*100:.2f}%"
        )
        lines.append(
            f"  Dup(172): share={dup_172['dup_share_pct']:.2f}% ({dup_172['n_dup']}/{dup_172['n_test']}) | "
            f"modal_agree={dup_172['modal_label_agree_pct']:.2f}% | any_agree={dup_172['any_label_agree_pct']:.2f}% | "
            f"acc_dup={dup_172['acc_dup_pct']:.2f}% vs acc_nondup={dup_172['acc_nondup_pct']:.2f}%"
        )
        lines.append(
            f"  Dup(sel): share={dup_sel['dup_share_pct']:.2f}% ({dup_sel['n_dup']}/{dup_sel['n_test']}) | "
            f"modal_agree={dup_sel['modal_label_agree_pct']:.2f}% | any_agree={dup_sel['any_label_agree_pct']:.2f}% | "
            f"acc_dup={dup_sel['acc_dup_pct']:.2f}% vs acc_nondup={dup_sel['acc_nondup_pct']:.2f}%"
        )

    lines.append("\n=== SUMMARY OVER 5 SEEDS (MEAN +/- STD) ===")
    lines.append(f"  n_features_selected:       {fmt_mean_std([m['n_selected'] for m in seed_metrics])}")
    lines.append(f"  Accuracy (%):              {fmt_mean_std([m['accuracy']*100 for m in seed_metrics], '%')}")
    lines.append(f"  Cohen's Kappa (%):         {fmt_mean_std([m['kappa']*100 for m in seed_metrics], '%')}")
    lines.append(f"  Macro-F1 (67 fam, %):      {fmt_mean_std([m['macro_f1']*100 for m in seed_metrics], '%')}")
    lines.append(f"  Weighted-F1 (%):           {fmt_mean_std([m['weighted_f1']*100 for m in seed_metrics], '%')}")
    lines.append(f"  Macro-F1 excl. 4 generic:  {fmt_mean_std([m['macro_f1_excl_generic']*100 for m in seed_metrics], '%')} "
                 "(mean per-family F1 across the 63 non-generic classes under the 67-class model)")

    lines.append("\n=== DUPLICATE AUDIT SUMMARY OVER 5 SEEDS (MEAN +/- STD) ===")
    for tag, dlist in [("All 172 features", dup_172_list), ("RFECV-selected features", dup_sel_list)]:
        lines.append(f"[{tag}]")
        lines.append(f"  Test duplicate share (%):        {fmt_mean_std([d['dup_share_pct'] for d in dlist], '%')}")
        lines.append(f"  Modal train label agreement (%): {fmt_mean_std([d['modal_label_agree_pct'] for d in dlist], '%')}")
        lines.append(f"  Any train label agreement (%):   {fmt_mean_std([d['any_label_agree_pct'] for d in dlist], '%')}")
        lines.append(f"  Accuracy on duplicates (%):      {fmt_mean_std([d['acc_dup_pct'] for d in dlist], '%')}")
        lines.append(f"  Accuracy on non-duplicates (%):  {fmt_mean_std([d['acc_nondup_pct'] for d in dlist], '%')}")

    lines.append("\n=== NUMERIC FEATURES SELECTION FREQUENCY (out of 5 seeds) ===")
    for col in NUMERIC_MAPPED_COLS:
        lines.append(f"  {col}: {selected_feature_counts[col]}/5")

    lines.append(f"\nTotal runtime: {time.perf_counter() - t_start:.1f}s")

    summary_txt = "\n".join(lines)
    (RESULTS_DIR / "random_baseline.txt").write_text(summary_txt + "\n", encoding="utf-8")

    # Per-family table
    pf_lines = [
        "=== PER-FAMILY RECALL, PRECISION & F1 (STRATIFIED 70/30, 5 SEEDS MEAN +/- STD) ===",
        f"Test set size per seed = {int(per_fam_support[0].sum())} rows across {n_fams} families.",
        f"{'Family':30s} | {'Generic':7s} | {'TestN':5s} | {'Recall (%)':17s} | {'Precision (%)':17s} | {'F1 (%)':17s}",
        "-" * 106,
    ]
    rows_pf = []
    for i, fam in enumerate(kept_families):
        rec_m, rec_s = per_fam_recall[:, i].mean() * 100, per_fam_recall[:, i].std(ddof=1) * 100
        pre_m, pre_s = per_fam_prec[:, i].mean() * 100, per_fam_prec[:, i].std(ddof=1) * 100
        f1_m, f1_s = per_fam_f1[:, i].mean() * 100, per_fam_f1[:, i].std(ddof=1) * 100
        sup_n = int(per_fam_support[0, i])
        is_gen = "YES" if fam in GENERIC_FAMILIES else "no"
        rows_pf.append((rec_m, f"{fam:30s} | {is_gen:7s} | {sup_n:5d} | {rec_m:6.2f} +/- {rec_s:5.2f} | {pre_m:6.2f} +/- {pre_s:5.2f} | {f1_m:6.2f} +/- {f1_s:5.2f}"))
    # Sort ascending by mean recall so weakest families appear at top
    rows_pf.sort(key=lambda t: t[0])
    pf_lines.extend(line for _, line in rows_pf)
    (RESULTS_DIR / "per_family_baseline.txt").write_text("\n".join(pf_lines) + "\n", encoding="utf-8")

    print(summary_txt)


if __name__ == "__main__":
    main()

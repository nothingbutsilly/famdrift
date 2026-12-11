"""Step 0 (date-cluster check), Step 1 (shared filtered dataset manifest), and RFECV timing probe.

Usage:
    .venv/Scripts/python.exe scripts/step0_step1_prepare.py
"""

from pathlib import Path
import time
import zipfile
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

BASE_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = BASE_DIR / "data" / "kronodroid" / "real_device" / "real_malware_v1.zip"
RESULTS_DIR = BASE_DIR / "results"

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


def load_real_malware() -> pd.DataFrame:
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv_name) as f:
            return pd.read_csv(f, low_memory=False)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    perm_cols = cols[cols.index("ACCEPT_HANDOVER") : cols.index("WRITE_VOICEMAIL") + 1]
    feature_cols = NUMERIC_MAPPED_COLS + perm_cols
    assert len(perm_cols) == 166, f"Expected 166 permissions, got {len(perm_cols)}"
    assert len(feature_cols) == 172, f"Expected 172 mapped features, got {len(feature_cols)}"
    return feature_cols


def run_step0_date_clusters(df: pd.DataFrame, feature_cols: list[str]) -> str:
    lines: list[str] = []
    lines.append("=== STEP 0: DATE-CLUSTER CHECK (Top 6 HighestModDate excl. '2/29/2008' & '1980-00-00') ===")
    lines.append(f"Evaluated on raw real_malware_v1.csv ({len(df)} rows) prior to any dropping.")

    raw_dates = df["HighestModDate"].astype(str).str.strip()
    vc_dates = raw_dates[~raw_dates.isin(["2/29/2008", "1980-00-00"])].value_counts()
    top6 = vc_dates.head(6)

    for dt_str, total_cnt in top6.items():
        sub = df[raw_dates == dt_str]
        n_null_fam = int(sub["MalFamily"].isna().sum())
        n_null_feat = int(sub[feature_cols].isna().any(axis=1).sum())
        n_distinct_fam = int(sub["MalFamily"].nunique(dropna=True))
        top5_fam = sub["MalFamily"].fillna("<NULL>").value_counts().head(5)
        top1_share = 100.0 * int(top5_fam.iloc[0]) / len(sub)

        # Exact duplicate check on 172 features (sentinel -1 for NaN manifest counts so comparisons are explicit)
        feat_df = sub[feature_cols].fillna(-1)
        dup_mask = feat_df.duplicated(keep=False)
        dup_share = 100.0 * int(dup_mask.sum()) / len(sub)

        lines.append(f"\nDate {dt_str!r}: rows={len(sub)}, distinct_families(non-null)={n_distinct_fam}, "
                     f"null_MalFamily={n_null_fam}, null_in_172_feats={n_null_feat}")
        lines.append(f"  Top 5 families: {top5_fam.to_dict()}")
        lines.append(f"  Top family share: {top1_share:.2f}% ({top5_fam.index[0]}: {int(top5_fam.iloc[0])}/{len(sub)})")
        lines.append(f"  Exact 172-feature duplicate share within this date: {dup_share:.2f}% ({int(dup_mask.sum())}/{len(sub)})")

    return "\n".join(lines)


def run_step1_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, str, list[str], pd.Series]:
    lines: list[str] = []
    lines.append("=== STEP 1: SHARED FILTERED DATASET CASCADE (real_malware_v1.csv) ===")
    lines.append(f"0. Raw real_malware_v1.csv rows:               {len(df)}")

    # 1. Drop null MalFamily
    df1 = df[df["MalFamily"].notna()].copy()
    lines.append(f"1. After dropping null MalFamily:              {len(df1)} (dropped {len(df) - len(df1)})")

    # 2. Drop manifest-null rows
    df2 = df1[df1[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)].copy()
    lines.append(f"2. After dropping manifest-null rows:          {len(df2)} (dropped {len(df1) - len(df2)})")

    # 3. Drop invalid / '1980-00-00' / 1980 / future (>2020) / <2008 dates
    raw_h = df2["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    valid_date_mask = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)
    df3 = df2[valid_date_mask].copy()
    df3["_h_year"] = parsed_h[valid_date_mask].dt.year.astype(int)
    df3["_h_str"] = raw_h[valid_date_mask]
    lines.append(f"3. After dropping invalid/1980/future dates:   {len(df3)} (dropped {len(df2) - len(df3)})")

    # 4. Drop '2/29/2008'
    df4 = df3[df3["_h_str"] != "2/29/2008"].copy()
    lines.append(f"4. After dropping '2/29/2008':                 {len(df4)} (dropped {len(df3) - len(df4)})")

    # 5. Keep only families with >= 20 samples in training window (<= 2016)
    train_win = df4[df4["_h_year"] <= 2016]
    vc_train = train_win["MalFamily"].value_counts()
    kept_families = sorted(vc_train[vc_train >= 20].index.tolist())
    df5 = df4[df4["MalFamily"].isin(kept_families)].copy()
    lines.append(f"5. Kept families (>=20 in <=2016 train win):   {len(kept_families)} families")
    lines.append(f"   Final shared filtered rows (2008-2020):     {len(df5)} (dropped {len(df4) - len(df5)})")
    lines.append(f"   Train window (<=2016) kept rows:           {int((df5['_h_year'] <= 2016).sum())}")
    lines.append(f"   Test window (>2016) kept rows:              {int((df5['_h_year'] > 2016).sum())}")

    return df5, "\n".join(lines), kept_families, vc_train


def run_timing_probe(df_filtered: pd.DataFrame, feature_cols: list[str]) -> str:
    lines: list[str] = []
    lines.append("\n=== RFECV TIMING PROBE ON SUBSAMPLE ===")
    X = df_filtered[feature_cols].to_numpy(dtype=np.float32)
    y = df_filtered["MalFamily"].to_numpy()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, _ = next(sss.split(X, y))
    X_tr, y_tr = X[train_idx], y[train_idx]

    # Subsample 2500 rows stratified from train set
    sub_n = 2500
    sss_sub = StratifiedShuffleSplit(n_splits=1, train_size=sub_n, random_state=42)
    sub_idx, _ = next(sss_sub.split(X_tr, y_tr))
    X_sub, y_sub = X_tr[sub_idx], y_tr[sub_idx]

    for step in [1, 5, 10]:
        t0 = time.perf_counter()
        est = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        sel = RFECV(estimator=est, step=step, cv=cv, scoring="accuracy", n_jobs=1)
        sel.fit(X_sub, y_sub)
        dt = time.perf_counter() - t0
        lines.append(
            f"  Subsample n={sub_n}, RF(n_est=50), cv=3, step={step:2d}: "
            f"{dt:.2f}s | n_selected={sel.n_features_} | best_cv_acc={sel.cv_results_['mean_test_score'].max():.4f}"
        )

    lines.append(f"  Full train size per seed = {len(X_tr)} rows (~{len(X_tr)/sub_n:.1f}x subsample rows).")
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_real_malware()
    feature_cols = get_feature_columns(df)

    step0_txt = run_step0_date_clusters(df, feature_cols)
    df_filtered, step1_txt, kept_families, vc_train = run_step1_filter(df)
    probe_txt = run_timing_probe(df_filtered, feature_cols)

    env_txt = (
        f"=== ENVIRONMENT ===\n"
        f"numpy={np.__version__}, pandas={pd.__version__}, scikit-learn={sklearn.__version__}\n"
        f"Mapped features verified: {len(feature_cols)} (6 numeric + 166 binary permissions)\n"
    )

    manifest_txt = "\n\n".join([env_txt, step0_txt, step1_txt, probe_txt])
    (RESULTS_DIR / "step0_step1_manifest.txt").write_text(manifest_txt, encoding="utf-8")

    # Save kept family list with train/total counts
    vc_total = df_filtered["MalFamily"].value_counts()
    fam_lines = ["family,train_le_2016_count,total_2008_2020_count,is_generic_bucket"]
    for fam in kept_families:
        fam_lines.append(f"{fam},{int(vc_train[fam])},{int(vc_total[fam])},{fam in GENERIC_FAMILIES}")
    (RESULTS_DIR / "kept_families.txt").write_text("\n".join(fam_lines) + "\n", encoding="utf-8")

    print(manifest_txt)


if __name__ == "__main__":
    main()

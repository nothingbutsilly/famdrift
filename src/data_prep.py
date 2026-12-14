"""Dataset loading, date-cluster inspection, row-filtering cascade, and deduplication utilities.

Writes the dataset filtering manifest and retained family list when executed directly:
    python src/data_prep.py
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

BASE_DIR = Path(__file__).resolve().parents[1]
ZIP_PATH = BASE_DIR / "data" / "kronodroid" / "real_device" / "real_malware_v1.zip"
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
DIAG_DIR = RESULTS_DIR / "diagnostics"
FIGURES_DIR = RESULTS_DIR / "figures"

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
    """Load the raw KronoDroid real-device malware CSV from its zip archive."""
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"KronoDroid dataset not found at {ZIP_PATH}. "
            "Clone https://github.com/aleguma/kronodroid.git into data/kronodroid (see data/README.md)."
        )
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected 1 CSV in {ZIP_PATH}, found: {csv_names}")
        with zf.open(csv_names[0]) as f:
            return pd.read_csv(f, low_memory=False)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the 172 mapped static features (6 numeric manifest/permission totals + 166 binary permissions)."""
    cols = list(df.columns)
    perm_cols = cols[cols.index("ACCEPT_HANDOVER") : cols.index("WRITE_VOICEMAIL") + 1]
    feature_cols = NUMERIC_MAPPED_COLS + perm_cols
    assert len(perm_cols) == 166, f"Expected 166 permissions, got {len(perm_cols)}"
    assert len(feature_cols) == 172, f"Expected 172 mapped features, got {len(feature_cols)}"
    return feature_cols


def load_clean_base(drop_feb29: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Load raw CSV and apply baseline validity filters (non-null labels/manifest, 2008-2020 dates)."""
    df = load_real_malware()
    feature_cols = get_feature_columns(df)

    df = df[df["MalFamily"].notna()].copy()
    df = df[df[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)].copy()
    raw_h = df["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    valid = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)
    df = df[valid].copy()
    df["_h_date"] = parsed_h[valid]
    df["_h_year"] = parsed_h[valid].dt.year.astype(int)
    df["_h_str"] = raw_h[valid]
    if drop_feb29:
        df = df[df["_h_str"] != "2/29/2008"].copy()
    df["_h_window"] = np.where(df["_h_year"].isin([2019, 2020]), "2019-2020", df["_h_year"].astype(str))
    return df, feature_cols


def apply_cutoff_filter(df_base: pd.DataFrame, cutoff_year: int) -> tuple[pd.DataFrame, list[str]]:
    """Retain families with >=20 samples in HighestModDate <= cutoff_year."""
    vc_train = df_base[df_base["_h_year"] <= cutoff_year]["MalFamily"].value_counts()
    kept_families = sorted(vc_train[vc_train >= 20].index.tolist())
    df_out = df_base[df_base["MalFamily"].isin(kept_families)].copy().reset_index(drop=True)
    return df_out, kept_families


def row_bytes_keys(arr: np.ndarray) -> list[bytes]:
    """Serialize float32 feature rows to exact byte keys for duplicate detection."""
    return [row.tobytes() for row in np.ascontiguousarray(arr)]


def make_dedup_dataset(df: pd.DataFrame, feature_cols: list[str], cutoff_year: int) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Collapse identical (172-feature vector, MalFamily) pairs keeping earliest HighestModDate."""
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


def save_rfecv_curve(rfecv: RFECV, label: str, out_lines: list[str]) -> None:
    """Append Seed 42 RFECV score trace in printable text form."""
    out_lines.append(f"=== RFECV CV-SCORE CURVE (Seed 42: {label}) ===")
    out_lines.append(f"Selected n_features = {rfecv.n_features_}")
    n_feats = rfecv.cv_results_["n_features"]
    mean_s = rfecv.cv_results_["mean_test_score"]
    std_s = rfecv.cv_results_["std_test_score"]
    out_lines.append("n_features | mean_cv_acc | std_cv_acc")
    for nf, ms, ss in zip(n_feats, mean_s, std_s):
        out_lines.append(f"{int(nf):10d} | {ms:11.6f} | {ss:10.6f}")
    out_lines.append("")


def format_env_summary(n_features: int) -> str:
    """Return a reproducible package-version and feature-count header."""
    return (
        f"=== ENVIRONMENT ===\n"
        f"numpy={np.__version__}, pandas={pd.__version__}, scikit-learn={sklearn.__version__}\n"
        f"Mapped features verified: {n_features} (6 numeric + 166 binary permissions)\n"
    )


def inspect_date_clusters(df: pd.DataFrame, feature_cols: list[str]) -> str:
    """Inspect top-6 HighestModDate clusters (excl. sentinel/anomalous 1980-00-00 and 2/29/2008) on raw data."""
    lines: list[str] = []
    lines.append("=== DATE-CLUSTER CHECK (Top 6 HighestModDate excl. '2/29/2008' & '1980-00-00') ===")
    lines.append(f"Evaluated on raw real_malware_v1.csv ({len(df)} rows) prior to any dropping.")

    raw_dates = df["HighestModDate"].astype(str).str.strip()
    vc_dates = raw_dates[~raw_dates.isin(["2/29/2008", "1980-00-00"])].value_counts()
    top6 = vc_dates.head(6)

    for dt_str, _ in top6.items():
        sub = df[raw_dates == dt_str]
        n_null_fam = int(sub["MalFamily"].isna().sum())
        n_null_feat = int(sub[feature_cols].isna().any(axis=1).sum())
        n_distinct_fam = int(sub["MalFamily"].nunique(dropna=True))
        top5_fam = sub["MalFamily"].fillna("<NULL>").value_counts().head(5)
        top1_share = 100.0 * int(top5_fam.iloc[0]) / len(sub)

        # Sentinel -1 makes missing manifest counts explicit during duplicate checking
        feat_df = sub[feature_cols].fillna(-1)
        dup_mask = feat_df.duplicated(keep=False)
        dup_share = 100.0 * int(dup_mask.sum()) / len(sub)

        lines.append(
            f"\nDate {dt_str!r}: rows={len(sub)}, distinct_families(non-null)={n_distinct_fam}, "
            f"null_MalFamily={n_null_fam}, null_in_172_feats={n_null_feat}"
        )
        lines.append(f"  Top 5 families: {top5_fam.to_dict()}")
        lines.append(f"  Top family share: {top1_share:.2f}% ({top5_fam.index[0]}: {int(top5_fam.iloc[0])}/{len(sub)})")
        lines.append(f"  Exact 172-feature duplicate share within this date: {dup_share:.2f}% ({int(dup_mask.sum())}/{len(sub)})")

    return "\n".join(lines)


def filter_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, str, list[str], pd.Series]:
    """Run the sequential filtering cascade and log per-step row counts."""
    lines: list[str] = []
    lines.append("=== DATASET FILTERING CASCADE (real_malware_v1.csv) ===")
    lines.append(f"0. Raw real_malware_v1.csv rows:               {len(df)}")

    df1 = df[df["MalFamily"].notna()].copy()
    lines.append(f"1. After dropping null MalFamily:              {len(df1)} (dropped {len(df) - len(df1)})")

    df2 = df1[df1[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)].copy()
    lines.append(f"2. After dropping manifest-null rows:          {len(df2)} (dropped {len(df1) - len(df2)})")

    raw_h = df2["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    valid_date_mask = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)
    df3 = df2[valid_date_mask].copy()
    df3["_h_year"] = parsed_h[valid_date_mask].dt.year.astype(int)
    df3["_h_str"] = raw_h[valid_date_mask]
    lines.append(f"3. After dropping invalid/1980/future dates:   {len(df3)} (dropped {len(df2) - len(df3)})")

    df4 = df3[df3["_h_str"] != "2/29/2008"].copy()
    lines.append(f"4. After dropping '2/29/2008':                 {len(df4)} (dropped {len(df3) - len(df4)})")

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
    """Measure RFECV step-size runtime tradeoff on a 2,500-row stratified subsample."""
    lines: list[str] = []
    lines.append("\n=== RFECV TIMING PROBE ON SUBSAMPLE ===")
    X = df_filtered[feature_cols].to_numpy(dtype=np.float32)
    y = df_filtered["MalFamily"].to_numpy()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, _ = next(sss.split(X, y))
    X_tr, y_tr = X[train_idx], y[train_idx]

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
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_real_malware()
    feature_cols = get_feature_columns(df)

    cluster_txt = inspect_date_clusters(df, feature_cols)
    df_filtered, cascade_txt, kept_families, vc_train = filter_dataset(df)
    probe_txt = run_timing_probe(df_filtered, feature_cols)

    env_txt = format_env_summary(len(feature_cols))

    manifest_txt = "\n\n".join([env_txt, cluster_txt, cascade_txt, probe_txt])
    (DIAG_DIR / "filtering_manifest.txt").write_text(manifest_txt + "\n", encoding="utf-8")

    vc_total = df_filtered["MalFamily"].value_counts()
    fam_lines = ["family,train_le_2016_count,total_2008_2020_count,is_generic_bucket"]
    for fam in kept_families:
        fam_lines.append(f"{fam},{int(vc_train[fam])},{int(vc_total[fam])},{fam in GENERIC_FAMILIES}")
    (DIAG_DIR / "retained_families.txt").write_text("\n".join(fam_lines) + "\n", encoding="utf-8")

    print(manifest_txt)


if __name__ == "__main__":
    main()

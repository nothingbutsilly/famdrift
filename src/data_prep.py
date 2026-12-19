"""Dataset loading, date-cluster inspection, row-filtering cascade, and deduplication utilities.

Writes the dataset filtering manifest and retained family list when executed directly:
    python src/data_prep.py
"""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
import argparse
import time
import zipfile
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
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

ENGINEERED_RATIO_COLS = [
    "perm_per_activity",
    "custom_perm_ratio",
    "intents_per_component",
    "service_activity_ratio",
    "receiver_intent_ratio",
]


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


def parse_clean_dates(df: pd.DataFrame, drop_feb29: bool = True) -> pd.DataFrame:
    """Parse HighestModDate, filter to valid 2008-2020 dates (optionally dropping 2/29/2008), and add date helper columns."""
    raw_h = df["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h, format="%m/%d/%Y", errors="coerce")
    valid = parsed_h.notna() & (parsed_h.dt.year >= 2008) & (parsed_h.dt.year <= 2020)
    if drop_feb29:
        valid = valid & (raw_h != "2/29/2008")
    out = df[valid].copy()
    out["_h_date"] = parsed_h[valid]
    out["_h_year"] = parsed_h[valid].dt.year.astype(int)
    out["_h_str"] = raw_h[valid]
    out["_h_window"] = np.where(out["_h_year"].isin([2019, 2020]), "2019-2020", out["_h_year"].astype(str))
    return out


def load_clean_base(drop_feb29: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Load raw CSV and apply baseline validity filters (non-null labels/manifest, 2008-2020 dates)."""
    df = load_real_malware()
    feature_cols = get_feature_columns(df)

    df = df[df["MalFamily"].notna()].copy()
    df = df[df[MANIFEST_NULL_CHECK_COLS].notna().all(axis=1)].copy()
    df = parse_clean_dates(df, drop_feb29=drop_feb29)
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


def add_engineered_features(
    df: pd.DataFrame,
    base_feature_cols: list[str],
    include_log1p: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Derive row-wise manifest ratio features and optional log1p numeric transforms without mutating df."""
    out = df.copy()
    activities = out["Activities"].to_numpy(dtype=np.float64)
    nr_services = out["NrServices"].to_numpy(dtype=np.float64)
    nr_receivers = out["NrIntReceivers"].to_numpy(dtype=np.float64)
    total_intents = out["TotalIntentFilters"].to_numpy(dtype=np.float64)
    total_perm = out["total_perm"].to_numpy(dtype=np.float64)
    nr_custom = out["nr_custom"].to_numpy(dtype=np.float64)

    new_cols: dict[str, np.ndarray] = {
        "perm_per_activity": total_perm / np.maximum(1.0, activities),
        "custom_perm_ratio": nr_custom / np.maximum(1.0, total_perm),
        "intents_per_component": total_intents / np.maximum(1.0, activities + nr_services + nr_receivers),
        "service_activity_ratio": nr_services / np.maximum(1.0, activities + nr_services),
        "receiver_intent_ratio": nr_receivers / np.maximum(1.0, total_intents),
    }
    if include_log1p:
        for col in NUMERIC_MAPPED_COLS:
            vals = out[col].to_numpy(dtype=np.float64)
            new_cols[f"log1p_{col}"] = np.log1p(np.maximum(0.0, vals))

    for name, values in new_cols.items():
        out[name] = values

    return out, list(base_feature_cols) + list(new_cols.keys())


def compute_inverse_duplicate_weights(
    X_base: np.ndarray,
    y: np.ndarray | Sequence[object] | None = None,
    mode: str = "vec",
    power: float = 1.0,
) -> np.ndarray:
    """Compute mean-1-normalized 1 / count**power sample weights from exact float32 row byte keys."""
    if mode not in ("vec", "vec_label"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'vec' or 'vec_label'.")
    if power < 0:
        raise ValueError(f"power must be >= 0, got {power}")

    X_arr = np.asarray(X_base, dtype=np.float32)
    if X_arr.ndim != 2:
        raise ValueError(f"X_base must be 2D, got shape {X_arr.shape}")
    n_rows = X_arr.shape[0]
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)

    keys = row_bytes_keys(X_arr)
    if mode == "vec":
        counts_map = Counter(keys)
        counts = np.array([counts_map[k] for k in keys], dtype=np.float64)
    else:
        if y is None:
            raise ValueError("y must be provided when mode='vec_label'.")
        y_arr = np.asarray(y)
        if y_arr.shape[0] != n_rows:
            raise ValueError(f"y length ({y_arr.shape[0]}) does not match X_base rows ({n_rows}).")
        pair_keys = [(k, y_i.item() if isinstance(y_i, np.generic) else y_i) for k, y_i in zip(keys, y_arr)]
        counts_map = Counter(pair_keys)
        counts = np.array([counts_map[pk] for pk in pair_keys], dtype=np.float64)

    raw = 1.0 / (counts ** float(power))
    return raw / raw.mean()


def compute_temporal_recency_weights(
    years: np.ndarray | pd.Series | Sequence[int | float],
    cutoff_year: int = 2016,
    half_life: float = 2.0,
    min_weight: float = 0.10,
) -> np.ndarray:
    """Compute mean-1-normalized floored exponential temporal decay weights toward cutoff_year."""
    if half_life <= 0:
        raise ValueError(f"half_life must be > 0, got {half_life}")
    if min_weight < 0:
        raise ValueError(f"min_weight must be >= 0, got {min_weight}")

    yr_arr = np.asarray(years, dtype=np.float64)
    if yr_arr.size == 0:
        return np.empty(0, dtype=np.float64)

    age = np.maximum(0.0, float(cutoff_year) - yr_arr)
    raw = np.maximum(float(min_weight), np.exp(-np.log(2.0) * age / float(half_life)))
    return raw / raw.mean()


def collapse_exact_xy(
    X: np.ndarray,
    y: np.ndarray,
    weight_power: float = 1.0,
    normalize_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse identical (feature vector, label) rows using an exact raw-bytes 1D void key.

    Uses raw uint8 bytes of float32 X and int64 y (no float32 precision loss on y) and .ravel()
    to avoid NumPy 2.x (N, 1) broadcasting bugs. Returns (X_u, y_u, sample_weight) where
    raw weight = count ** weight_power (mean-1 normalized when normalize_weights=True).
    """
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    if X_c.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_c.shape}")
    y_c = np.ascontiguousarray(y, dtype=np.int64)
    if y_c.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y_c.shape}")
    n = X_c.shape[0]
    if y_c.shape[0] != n:
        raise ValueError(f"y length ({y_c.shape[0]}) does not match X rows ({n}).")
    if n == 0:
        return X_c.copy(), y_c.copy(), np.empty(0, dtype=np.float64)

    x_bytes = X_c.view(np.uint8).reshape(n, -1)
    y_bytes = y_c.view(np.uint8).reshape(n, 8)
    keys_raw = np.concatenate([x_bytes, y_bytes], axis=1)
    dt = np.dtype((np.void, keys_raw.shape[1]))
    _, u_idx, u_cnt = np.unique(keys_raw.view(dt).ravel(), return_index=True, return_counts=True)
    w = np.power(u_cnt.astype(np.float64), float(weight_power))
    if normalize_weights and w.size > 0:
        w = w / float(w.mean())
    return X_c[u_idx], y_c[u_idx], w


def dedup_rows_with_inverse(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique float32 feature rows and a 1D inverse index map (X_u[inv] == X)."""
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    if X_c.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_c.shape}")
    n = X_c.shape[0]
    if n == 0:
        return X_c.copy(), np.empty(0, dtype=np.int64)
    if X_c.shape[1] == 0:
        return X_c[:1].copy(), np.zeros(n, dtype=np.int64)

    row_bytes = X_c.view(np.uint8).reshape(n, -1)
    dt = np.dtype((np.void, row_bytes.shape[1]))
    _, u_idx, u_inv = np.unique(row_bytes.view(dt).ravel(), return_index=True, return_inverse=True)
    return X_c[u_idx], np.asarray(u_inv, dtype=np.int64).ravel()


def fit_transform_tfidf_permissions(
    X_tr: np.ndarray,
    X_eval_list: Sequence[np.ndarray],
    n_numeric: int = 6,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Apply log1p to numeric manifest counts and train-only sublinear TF-IDF to binary permissions."""
    X_tr_arr = np.asarray(X_tr, dtype=np.float32)
    if X_tr_arr.ndim != 2:
        raise ValueError(f"X_tr must be 2D, got shape {X_tr_arr.shape}")
    if n_numeric < 0 or n_numeric > X_tr_arr.shape[1]:
        raise ValueError(f"n_numeric ({n_numeric}) out of range for {X_tr_arr.shape[1]} columns.")

    tf = TfidfTransformer(sublinear_tf=True).fit(X_tr_arr[:, n_numeric:])

    def _transform(X_in: np.ndarray) -> np.ndarray:
        Xe = np.asarray(X_in, dtype=np.float32)
        if Xe.ndim != 2 or Xe.shape[1] != X_tr_arr.shape[1]:
            raise ValueError(
                f"Expected 2D array with {X_tr_arr.shape[1]} columns, got shape {Xe.shape}"
            )
        if Xe.shape[0] == 0:
            return np.empty((0, X_tr_arr.shape[1]), dtype=np.float32)
        num_part = np.log1p(np.maximum(0.0, Xe[:, :n_numeric])).astype(np.float32)
        perm_part = tf.transform(Xe[:, n_numeric:]).toarray().astype(np.float32)
        return np.hstack([num_part, perm_part])

    return _transform(X_tr_arr), [_transform(Xe) for Xe in X_eval_list]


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

    df3 = parse_clean_dates(df2, drop_feb29=False)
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare KronoDroid data and inspect filtering cascade.")
    parser.add_argument(
        "--no-timing-diff",
        action="store_true",
        help="Skip run_timing_probe so filtering_manifest.txt contains no wall-clock timing diffs.",
    )
    parser.add_argument(
        "--skip-manifest-write",
        action="store_true",
        help="Print manifest summary without overwriting diagnostics files.",
    )
    args = parser.parse_args(argv)

    df = load_real_malware()
    feature_cols = get_feature_columns(df)

    cluster_txt = inspect_date_clusters(df, feature_cols)
    df_filtered, cascade_txt, kept_families, vc_train = filter_dataset(df)
    env_txt = format_env_summary(len(feature_cols))

    manifest_sections = [env_txt, cluster_txt, cascade_txt]
    if not args.no_timing_diff:
        manifest_sections.append(run_timing_probe(df_filtered, feature_cols))
    manifest_txt = "\n\n".join(manifest_sections)

    if not args.skip_manifest_write:
        DIAG_DIR.mkdir(parents=True, exist_ok=True)
        (DIAG_DIR / "filtering_manifest.txt").write_text(manifest_txt + "\n", encoding="utf-8")

        vc_total = df_filtered["MalFamily"].value_counts()
        fam_lines = ["family,train_le_2016_count,total_2008_2020_count,is_generic_bucket"]
        for fam in kept_families:
            fam_lines.append(f"{fam},{int(vc_train[fam])},{int(vc_total[fam])},{fam in GENERIC_FAMILIES}")
        (DIAG_DIR / "retained_families.txt").write_text("\n".join(fam_lines) + "\n", encoding="utf-8")

    print(manifest_txt)


if __name__ == "__main__":
    main()

"""Verify KronoDroid feature consistency, null overlap, SHA-256 deduplication, and date ranges."""

from pathlib import Path
import zipfile
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "kronodroid"
DATASETS = {
    "emulator_malware": DATA_DIR / "emulator" / "emu_malware_v1.zip",
    "real_device_malware": DATA_DIR / "real_device" / "real_malware_v1.zip",
}


def load_csv(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv_name) as f:
            return pd.read_csv(f, low_memory=False)


def inspect_one(label: str, df: pd.DataFrame) -> None:
    print(f"\n==================== {label} ====================")
    cols = list(df.columns)
    perm_cols = cols[cols.index("ACCEPT_HANDOVER") : cols.index("WRITE_VOICEMAIL") + 1]
    print(f"Permission binary columns count: {len(perm_cols)}")

    # 1. Permission sums vs aggregate columns
    perm_sum = df[perm_cols].sum(axis=1)
    nds_sum = df["normal"] + df["dangerous"] + df["signature"]
    perm_df = pd.DataFrame({
        "perm_sum_166": perm_sum,
        "nr_permissions": df["nr_permissions"],
        "nds_sum": nds_sum,
        "nr_custom": df["nr_custom"],
        "custom_yes": df["custom_yes"],
        "total_perm": df["total_perm"],
        "nr_perm+custom": df["nr_permissions"] + df["nr_custom"],
        "nds+custom": nds_sum + df["nr_custom"],
    })
    print("\n--- Permission & Custom Perm Agreement Rates ---")
    print("  perm_sum_166 == nr_permissions:", int((perm_df["perm_sum_166"] == perm_df["nr_permissions"]).sum()), "/", len(df))
    print("  perm_sum_166 == nds_sum:", int((perm_df["perm_sum_166"] == perm_df["nds_sum"]).sum()), "/", len(df))
    print("  nr_permissions == nds_sum:", int((perm_df["nr_permissions"] == perm_df["nds_sum"]).sum()), "/", len(df))
    print("  total_perm == nr_permissions + nr_custom:", int((perm_df["total_perm"] == perm_df["nr_perm+custom"]).sum()), "/", len(df))
    print("  total_perm == nds_sum + nr_custom:", int((perm_df["total_perm"] == perm_df["nds+custom"]).sum()), "/", len(df))
    print("  (nr_custom > 0) == (custom_yes == 1):", int(((df["nr_custom"] > 0) == (df["custom_yes"] == 1)).sum()), "/", len(df))

    # Print 5 rows: prioritize rows where perm_sum_166 != nr_permissions or nr_custom > 0
    diff_mask = (perm_df["perm_sum_166"] != perm_df["nr_permissions"]) & (df["nr_custom"] > 0)
    sample_idx = perm_df[diff_mask].head(3).index.tolist()
    if len(sample_idx) < 5:
        extra = perm_df.drop(index=sample_idx).head(5 - len(sample_idx)).index.tolist()
        sample_idx.extend(extra)
    print("\n--- 5 Sample Rows: Permission Columns ---")
    print(perm_df.loc[sample_idx].to_string())

    # 2. Manifest & Intent columns side-by-side
    int_cols = [
        "Activities", "NrServices", "TotalIntentFilters",
        "NrIntServices", "NrIntServicesActions",
        "NrIntActivities", "NrIntActivitiesActions",
        "NrIntReceivers", "NrIntReceiversActions",
    ]
    mdf = df[int_cols].copy()
    mdf["sum_NrInt_comp"] = mdf["NrIntServices"] + mdf["NrIntActivities"] + mdf["NrIntReceivers"]
    mdf["sum_NrInt_act"] = mdf["NrIntServicesActions"] + mdf["NrIntActivitiesActions"] + mdf["NrIntReceiversActions"]
    valid_m = mdf.dropna()
    print("\n--- Manifest & Intent Agreement (on non-null rows:", len(valid_m), ") ---")
    print("  TotalIntentFilters == sum(NrIntServices+NrIntActivities+NrIntReceivers):",
          int((valid_m["TotalIntentFilters"] == valid_m["sum_NrInt_comp"]).sum()), "/", len(valid_m))
    print("  TotalIntentFilters == sum(NrInt*Actions):",
          int((valid_m["TotalIntentFilters"] == valid_m["sum_NrInt_act"]).sum()), "/", len(valid_m))
    print("  NrIntServices <= NrServices:",
          int((valid_m["NrIntServices"] <= valid_m["NrServices"]).sum()), "/", len(valid_m))
    print("  NrIntActivities <= Activities:",
          int((valid_m["NrIntActivities"] <= valid_m["Activities"]).sum()), "/", len(valid_m))

    nz_m = valid_m[(valid_m["TotalIntentFilters"] > 0) & (valid_m["NrIntReceivers"] > 0)].head(5)
    print("\n--- 5 Sample Rows: Manifest & Intent Columns ---")
    print(nz_m.to_string())

    # 3. Nulls pattern
    manifest_null_matrix = df[int_cols].isna()
    any_m_null = manifest_null_matrix.any(axis=1)
    all_m_null = manifest_null_matrix.all(axis=1)
    fam_null = df["MalFamily"].isna()
    print("\n--- Nulls Overlap ---")
    print(f"  Rows with ANY manifest col null: {int(any_m_null.sum())}")
    print(f"  Rows with ALL 9 manifest cols null: {int(all_m_null.sum())}")
    print(f"  Rows with MalFamily null: {int(fam_null.sum())}")
    print(f"  Rows with BOTH manifest null AND MalFamily null: {int((any_m_null & fam_null).sum())}")
    print(f"  Total rows remaining if dropping manifest-null OR MalFamily-null: {int((~(any_m_null | fam_null)).sum())} / {len(df)}")

    # 4. Dedup by sha256
    n_unique_sha = df["sha256"].nunique()
    print("\n--- Deduplication (sha256) ---")
    print(f"  Total rows: {len(df)}, unique sha256: {n_unique_sha}, duplicate sha256 rows: {len(df) - n_unique_sha}")

    # 5. Date columns & year distribution
    date_cols = [c for c in ["FirstModDate", "LastModDate", "EarliestModDate", "HighestModDate"] if c in df.columns]
    print("\n--- Date Columns Inspection ---")
    for dcol in date_cols:
        parsed = pd.to_datetime(df[dcol], errors="coerce")
        n_bad = int(parsed.isna().sum())
        years = parsed.dt.year
        out_of_range = int(((years < 2008) | (years > 2021)).sum())
        yr_counts = years.value_counts(dropna=False).sort_index().to_dict()
        print(f"  {dcol}: unparseable={n_bad}, outside_2008_2021={out_of_range}")
        print(f"    year counts: {yr_counts}")

    # 6. Top 20 MalFamily labels
    print("\n--- Top 20 MalFamily Values (raw, before dedup/filtering) ---")
    print(df["MalFamily"].value_counts(dropna=False).head(20).to_string())


def main() -> None:
    for label, zpath in DATASETS.items():
        df = load_csv(zpath)
        inspect_one(label, df)


if __name__ == "__main__":
    main()

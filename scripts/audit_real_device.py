"""Pre-modeling audit of KronoDroid real_malware_v1.csv:
1. Raw date-string audit (NaT strings, mixed formats, and 2008 bucket exact dates).
2. Intent filter consistency (TotalIntentFilters vs component and action sums).
3. Per-year sample and MalFamily distributions by HighestModDate after clean filtering.
"""

from pathlib import Path
import re
import zipfile
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = BASE_DIR / "data" / "kronodroid" / "real_device" / "real_malware_v1.zip"
OUT_PATH = BASE_DIR / "results" / "audits" / "real_device_audit.txt"

MANIFEST_COLS = [
    "Activities", "NrIntServices", "NrIntServicesActions",
    "NrIntActivities", "NrIntActivitiesActions",
    "NrIntReceivers", "NrIntReceiversActions",
    "TotalIntentFilters", "NrServices",
]


def load_real_malware() -> pd.DataFrame:
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv_name) as f:
            return pd.read_csv(f, low_memory=False)


def classify_date_shape(val: str) -> str:
    s = str(val).strip()
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", s):
        parts = s.split("/")
        a, b = int(parts[0]), int(parts[1])
        if a > 12:
            return "D/M/YYYY (first>12)"
        if b > 12:
            return "M/D/YYYY (second>12)"
        return "X/Y/YYYY (both<=12)"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", s):
        return "ISO YYYY-MM-DD..."
    return f"OTHER:{s[:40]}"


def main() -> None:
    df = load_real_malware()
    lines: list[str] = []
    lines.append(f"Loaded real_malware_v1.csv: {df.shape[0]} rows x {df.shape[1]} columns")

    # 1. Raw-string date audit
    lines.append("\n=== 1. RAW DATE-STRING AUDIT (HighestModDate & EarliestModDate) ===")
    for col in ["HighestModDate", "EarliestModDate"]:
        raw = df[col].astype(str).str.strip()
        parsed_default = pd.to_datetime(raw, errors="coerce")
        parsed_mixed = pd.to_datetime(raw, format="mixed", errors="coerce")
        parsed_mdy = pd.to_datetime(raw, format="%m/%d/%Y", errors="coerce")
        lines.append(f"\n[{col}]")
        lines.append(f"  NaT with default to_datetime: {int(parsed_default.isna().sum())}")
        lines.append(f"  NaT with format='mixed':      {int(parsed_mixed.isna().sum())}")
        lines.append(f"  NaT with format='%m/%d/%Y':   {int(parsed_mdy.isna().sum())}")

        nat_mask = parsed_default.isna()
        nat_vals = raw[nat_mask]
        lines.append(f"  Top 20 raw strings among default-NaT ({int(nat_mask.sum())} rows):")
        for k, v in nat_vals.value_counts().head(20).items():
            lines.append(f"    {k!r}: {v}")

        shapes = raw.map(classify_date_shape).value_counts()
        lines.append("  All raw string shape counts:")
        for k, v in shapes.items():
            lines.append(f"    {k}: {v}")

        # Inspect 2008 bucket
        yr = parsed_mixed.dt.year
        in_2008 = raw[yr == 2008]
        lines.append(f"  Exact dates in 2008 bucket ({len(in_2008)} rows), top 15:")
        for k, v in in_2008.value_counts().head(15).items():
            lines.append(f"    {k!r}: {v}")

        # Inspect 1980 bucket too
        in_1980 = raw[yr == 1980]
        lines.append(f"  Exact dates in 1980 bucket ({len(in_1980)} rows), top 10:")
        for k, v in in_1980.value_counts().head(10).items():
            lines.append(f"    {k!r}: {v}")

    # 2. Intent filters vs component sum and action sum
    lines.append("\n=== 2. INTENT FILTERS AUDIT (non-null manifest rows) ===")
    valid_m = df.dropna(subset=MANIFEST_COLS).copy()
    comp_sum = valid_m["NrIntServices"] + valid_m["NrIntActivities"] + valid_m["NrIntReceivers"]
    act_sum = valid_m["NrIntServicesActions"] + valid_m["NrIntActivitiesActions"] + valid_m["NrIntReceiversActions"]

    lines.append(f"Valid manifest rows: {len(valid_m)} / {len(df)}")
    lines.append(f"  TotalIntentFilters <  comp_sum: {int((valid_m['TotalIntentFilters'] < comp_sum).sum())}")
    lines.append(f"  TotalIntentFilters == comp_sum: {int((valid_m['TotalIntentFilters'] == comp_sum).sum())}")
    lines.append(f"  TotalIntentFilters >  comp_sum: {int((valid_m['TotalIntentFilters'] > comp_sum).sum())}")
    lines.append(f"  TotalIntentFilters <  act_sum:  {int((valid_m['TotalIntentFilters'] < act_sum).sum())}")
    lines.append(f"  TotalIntentFilters == act_sum:  {int((valid_m['TotalIntentFilters'] == act_sum).sum())}")
    lines.append(f"  TotalIntentFilters >  act_sum:  {int((valid_m['TotalIntentFilters'] > act_sum).sum())}")

    lt_examples = valid_m[valid_m["TotalIntentFilters"] < comp_sum][
        ["Activities", "NrServices", "TotalIntentFilters",
         "NrIntServices", "NrIntActivities", "NrIntReceivers",
         "NrIntServicesActions", "NrIntActivitiesActions", "NrIntReceiversActions"]
    ].head(8)
    lines.append("\nSample rows where TotalIntentFilters < comp_sum:")
    lines.append(lt_examples.to_string())

    # 3. Top exact HighestModDate strings overall (to spot any other spike/default dates)
    lines.append("\n=== 3. TOP 20 EXACT HighestModDate STRINGS OVERALL ===")
    top_dates = df["HighestModDate"].astype(str).str.strip().value_counts().head(20)
    for dt_str, cnt in top_dates.items():
        pct = 100.0 * cnt / len(df)
        lines.append(f"  {dt_str!r:15s}: {cnt:5d} ({pct:.2f}%)")

    # 4. Clean filtering (dropping 1980-00-00, out-of-range, and 2/29/2008) + per-year counts
    lines.append("\n=== 4. PER-YEAR COUNTS BY HighestModDate (AFTER DROPPING '2/29/2008') ===")
    raw_h_str = df["HighestModDate"].astype(str).str.strip()
    parsed_h = pd.to_datetime(raw_h_str, format="%m/%d/%Y", errors="coerce")
    df_clean = df.copy()
    df_clean["_h_str"] = raw_h_str
    df_clean["_h_date"] = parsed_h
    df_clean["_h_year"] = parsed_h.dt.year

    n0 = len(df_clean)
    n_fam_ok = int(df_clean["MalFamily"].notna().sum())
    mask_manifest_ok = df_clean["MalFamily"].notna() & df_clean[MANIFEST_COLS].notna().all(axis=1)
    n_manifest_ok = int(mask_manifest_ok.sum())
    mask_date_valid = mask_manifest_ok & df_clean["_h_year"].notna() & (df_clean["_h_year"] >= 2008) & (df_clean["_h_year"] <= 2020)
    n_date_ok = int(mask_date_valid.sum())
    mask_no_spike = mask_date_valid & (df_clean["_h_str"] != "2/29/2008")
    n_final_ok = int(mask_no_spike.sum())

    lines.append("Row filter cascade:")
    lines.append(f"  Raw rows:                               {n0}")
    lines.append(f"  After dropping null MalFamily:          {n_fam_ok} (dropped {n0 - n_fam_ok})")
    lines.append(f"  After dropping manifest parse nulls:    {n_manifest_ok} (dropped {n_fam_ok - n_manifest_ok})")
    lines.append(f"  After keeping HighestModDate 2008-2020: {n_date_ok} (dropped {n_manifest_ok - n_date_ok})")
    lines.append(f"  After dropping '2/29/2008' spike date:  {n_final_ok} (dropped {n_date_ok - n_final_ok})")

    sub = df_clean[mask_no_spike].copy()
    sub["_h_year"] = sub["_h_year"].astype(int)
    sub["_h_window"] = sub["_h_year"].astype(str)
    sub.loc[sub["_h_year"].isin([2019, 2020]), "_h_window"] = "2019-2020"

    lines.append("\nSamples and unique MalFamily per year (after dropping '2/29/2008'):")
    yr_summary = sub.groupby("_h_year").agg(
        samples=("MalFamily", "size"),
        families=("MalFamily", "nunique"),
    )
    lines.append(yr_summary.to_string())

    lines.append("\nSamples and unique MalFamily per window (2019-2020 merged):")
    win_summary = sub.groupby("_h_window").agg(
        samples=("MalFamily", "size"),
        families=("MalFamily", "nunique"),
    )
    lines.append(win_summary.to_string())

    # Candidate chronological splits (train_kept_rows strictly excludes <20 families)
    lines.append("\nCandidate chronological splits (min 20 samples per family in train window):")
    for cutoff in [2015, 2016, 2017]:
        tr = sub[sub["_h_year"] <= cutoff]
        te = sub[sub["_h_year"] > cutoff]
        vc_tr = tr["MalFamily"].value_counts()
        kept_fams = vc_tr[vc_tr >= 20].index
        tr_kept = tr[tr["MalFamily"].isin(kept_fams)]
        te_kept = te[te["MalFamily"].isin(kept_fams)]
        te_out = te[~te["MalFamily"].isin(kept_fams)]
        excl_pct = 100.0 * len(te_out) / len(te) if len(te) else 0.0
        win_counts = te_kept.groupby("_h_window").size().to_dict()
        lines.append(
            f"  Train <= {cutoff} | Test > {cutoff}: "
            f"kept_families={len(kept_fams)}, train_kept_rows={len(tr_kept)} (dropped_train_small={len(tr) - len(tr_kept)}), "
            f"test_kept_rows={len(te_kept)}, test_excluded_rows={len(te_out)} ({excl_pct:.2f}% of future test)"
        )
        lines.append(f"    Per-window test_kept_rows: {win_counts}")

    generic_buckets = ["Agent", "Malap", "FakeApp", "FakeInst"]
    gen_counts = sub[sub["MalFamily"].isin(generic_buckets)]["MalFamily"].value_counts().to_dict()
    lines.append(f"\nGeneric-looking label counts in clean subset ({len(sub)} rows): {gen_counts} (total={sum(gen_counts.values())}, {100.0*sum(gen_counts.values())/len(sub):.2f}%)")

    # Top 30 families year-by-year pivot
    top30_fams = sub["MalFamily"].value_counts().head(30).index
    pivot = pd.crosstab(sub[sub["MalFamily"].isin(top30_fams)]["MalFamily"], sub["_h_year"])
    pivot["TOTAL"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("TOTAL", ascending=False)
    lines.append("\nTop 30 MalFamily counts by HighestModDate year (after dropping '2/29/2008'):")
    lines.append(pivot.to_string())

    report = "\n".join(lines)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote audit report to {OUT_PATH} ({len(lines)} lines)")


if __name__ == "__main__":
    main()

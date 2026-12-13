"""Inspect raw KronoDroid malware CSV schemas, dtypes, null counts, and family distributions."""

from pathlib import Path
import zipfile
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "kronodroid"
OUT_PATH = BASE_DIR / "results" / "audits" / "kronodroid_columns_raw.txt"

DATASETS = {
    "emulator_malware": DATA_DIR / "emulator" / "emu_malware_v1.zip",
    "real_device_malware": DATA_DIR / "real_device" / "real_malware_v1.zip",
}


def load_csv_from_zip(zip_path: Path) -> tuple[str, pd.DataFrame]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected 1 CSV in {zip_path}, found: {csv_names}")
        csv_name = csv_names[0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False)
        return csv_name, df


def main() -> None:
    lines: list[str] = []
    dfs: dict[str, pd.DataFrame] = {}

    for label, zpath in DATASETS.items():
        csv_name, df = load_csv_from_zip(zpath)
        dfs[label] = df
        lines.append(f"=== {label} ({csv_name}) ===")
        lines.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")

        # Check candidate family/label and date/time columns
        meta_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in ["family", "malware", "date", "time", "year", "sha", "pkg", "package", "apk"])
        ]
        lines.append(f"Metadata/label/date-like columns: {meta_cols}")
        lines.append("")
        lines.append("ALL COLUMNS (index | name | dtype | null_count):")
        for idx, col in enumerate(df.columns):
            lines.append(f"  {idx:3d} | {col} | {df[col].dtype} | nulls={int(df[col].isna().sum())}")
        lines.append("")

    # Compare schemas between emulator and real_device
    emu_cols = list(dfs["emulator_malware"].columns)
    real_cols = list(dfs["real_device_malware"].columns)
    lines.append("=== SCHEMA COMPARISON (emulator vs real_device) ===")
    lines.append(f"Exact same column list in same order: {emu_cols == real_cols}")
    lines.append(f"Only in emulator: {sorted(set(emu_cols) - set(real_cols))}")
    lines.append(f"Only in real_device: {sorted(set(real_cols) - set(emu_cols))}")
    lines.append("")

    # Summary of family counts and timestamp samples
    for label, df in dfs.items():
        lines.append(f"=== SUMMARY FOR CUTOFFS: {label} ===")
        for col in df.columns:
            if "fam" in col.lower():
                vc = df[col].value_counts(dropna=False)
                lines.append(f"Family column '{col}': {vc.shape[0]} unique values")
                lines.append(f"  Families with >= 9 samples: {int((vc >= 9).sum())}")
                lines.append(f"  Families with >= 20 samples: {int((vc >= 20).sum())}")
                lines.append(f"  Top 10 families: {vc.head(10).to_dict()}")
                lines.append(f"  Bottom 10 families: {vc.tail(10).to_dict()}")
            if any(k in col.lower() for k in ["date", "time", "year"]):
                sample_vals = df[col].dropna().astype(str).head(5).tolist()
                lines.append(f"Timestamp-like column '{col}': nulls={int(df[col].isna().sum())}, sample_values={sample_vals}")
        lines.append("")

    report = "\n".join(lines)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote raw inspection report to {OUT_PATH} ({len(lines)} lines)")


if __name__ == "__main__":
    main()

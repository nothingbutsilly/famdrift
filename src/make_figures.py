"""Generate concise, colorblind-safe summary figures for README.md and extended results.

Usage:
    python src/make_figures.py [--mode {baseline,extended,all}]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = BASE_DIR / "results" / "tables"
OUT_DIR = BASE_DIR / "docs" / "figures"
RESULTS_FIGURES_DIR = BASE_DIR / "results" / "figures"

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#64748B"
C_DARK = "#111827"
C_GRID = "#E2E8F0"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": C_DARK,
            "xtick.color": C_DARK,
            "ytick.color": C_DARK,
            "text.color": C_DARK,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": C_GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
        }
    )


def save_fig(fig: plt.Figure, filename: str, out_dir: Path | None = None) -> Path:
    target_dir = OUT_DIR if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.18)
    plt.close(fig)
    size_bytes = out_path.stat().st_size
    size_kb = size_bytes / 1024.0
    try:
        disp = out_path.relative_to(BASE_DIR)
    except ValueError:
        disp = out_path
    print(f"Wrote {disp} ({size_bytes} bytes, {size_kb:.1f} KB)")
    if size_bytes >= 300 * 1024:
        raise ValueError(f"{filename} exceeds 300 KB ({size_kb:.1f} KB)")
    return out_path


def fig1_et18_regimes(ms: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    specs = [
        ("random_70_30", "all_67_families", "Random 70/30\n(67 fams)", C_BLUE),
        ("dedup_random_70_30", "matched_dedup_35_fams", "Dedup Random\n(Matched-35)", C_SKY),
        ("dedup_random_70_30", "all_66_families", "Dedup Random\n(All 66 fams)", C_GREEN),
        ("temporal_le2016", "POOLED_2017_2020_excl_SMSreg", "Time-Ordered\n(Excl. SMSreg, 37)", C_ORANGE),
        ("temporal_le2016", "POOLED_2017_2020", "Time-Ordered\n(Pooled, 38 fams)", C_VERMILION),
        ("dedup_temporal_le2016", "POOLED_2017_2020", "Dedup Time-Ordered\n(35 fams)", C_PURPLE),
    ]
    rows = []
    for reg, win, label, col in specs:
        r = ms[(ms["regime"] == reg) & (ms["window"] == win) & (ms["model"] == "ET18")].iloc[0]
        rows.append((label, float(r["acc_mean"]), float(r["acc_date_ci_lo"]), float(r["acc_date_ci_hi"]), col))

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(rows))[::-1]
    for yi, (_, m, lo, hi, col) in zip(y, rows):
        ax.barh(yi, m, height=0.58, color=col, edgecolor=C_DARK, linewidth=0.7, alpha=0.92)
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=C_DARK, elinewidth=1.6, capsize=4)
        ax.text(hi + 1.2, yi, f"{m:.2f}% [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=9.2, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 107)
    ax.set_xlabel("ET(18) Test Accuracy (%) with 95% Date-Clustered CI")
    ax.set_title("ET(18) Accuracy Across Random, Deduplicated, and Time-Ordered Splits")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "accuracy_across_splits.png", out_dir=out_dir)


def fig2_dedup_ladder(ms: pd.DataFrame, fc: pd.DataFrame, dg: pd.DataFrame, lad: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    r1 = ms[(ms["regime"] == "dedup_random_70_30") & (ms["window"] == "matched_dedup_35_fams") & (ms["model"] == "ET18")].iloc[0]
    r2 = fc[(fc["arm"] == "dedup_shuffled") & (fc["scope"] == "all")].iloc[0]
    r3 = dg[(dg["arm"] == "dedup_date_grouped_shuffled") & (dg["scope"] == "all")].iloc[0]
    r4 = ms[(ms["regime"] == "dedup_temporal_le2016") & (ms["window"] == "POOLED_2017_2020") & (ms["model"] == "ET18")].iloc[0]

    steps = [
        ("1. Dedup Random\nMatched-35", float(r1["acc_mean"]), float(r1["acc_date_ci_lo"]), float(r1["acc_date_ci_hi"]), C_BLUE, None),
        ("2. Row-Shuffled\n(Same Family Counts)", float(r2["acc_mean"]), float(r2["acc_date_ci_lo"]), float(r2["acc_date_ci_hi"]), C_SKY, float(lad.iloc[1]["acc_drop_from_prev_pt"])),
        ("3. Date-Grouped\nShuffled", float(r3["acc_mean"]), float(r3["acc_date_ci_lo"]), float(r3["acc_date_ci_hi"]), C_ORANGE, float(lad.iloc[2]["acc_drop_from_prev_pt"])),
        ("4. Dedup\nTime-Ordered", float(r4["acc_mean"]), float(r4["acc_date_ci_lo"]), float(r4["acc_date_ci_hi"]), C_VERMILION, float(lad.iloc[3]["acc_drop_from_prev_pt"])),
    ]

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    x = np.arange(len(steps))
    vals = [s[1] for s in steps]
    lo_err = [s[1] - s[2] for s in steps]
    hi_err = [s[3] - s[1] for s in steps]
    cols = [s[4] for s in steps]

    ax.bar(x, vals, width=0.54, color=cols, edgecolor=C_DARK, linewidth=0.8, alpha=0.92)
    ax.errorbar(x, vals, yerr=[lo_err, hi_err], fmt="none", ecolor=C_DARK, elinewidth=1.7, capsize=5)

    for xi, (_, v, lo, hi, _, _) in zip(x, steps):
        ax.text(xi, hi + 1.5, f"{v:.2f}%\n[{lo:.2f}, {hi:.2f}]", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    delta_labels = [
        (0, 1, 66.5, "-12.95 pts\n(family proportions)"),
        (1, 2, 57.5, "+2.29 pts\n(date grouping)"),
        (2, 3, 57.5, "-17.69 pts\n(time-ordered split effect)"),
    ]
    for i0, i1, ybox, txt in delta_labels:
        ax.text(
            (i0 + i1) / 2.0,
            ybox,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in steps], fontsize=9.3)
    ax.set_ylim(0, 79)
    ax.set_ylabel("ET(18) Accuracy (%) [95% Date CI]")
    ax.set_title("Four-Step Decomposition of the 28.35-pt Matched-35 Dedup Gap")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        -0.04,
        "Note: Macro-F1 moves the other way in step 3 (24.13 -> 20.50); CIs overlap (Robtes/Airpush composition mismatch applies).",
        ha="center",
        va="top",
        fontsize=8.4,
        color="#475569",
    )
    save_fig(fig, "dedup_gap_decomposition.png", out_dir=out_dir)


def fig3_et18_vs_et500(r3e: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    et18 = r3e[r3e["model"] == "ET18_all172"].iloc[0]
    et500 = r3e[r3e["model"] == "ET500_all172"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), sharey=True)
    panels = [
        ("Pooled 2017-2020 (n=8,921)", "acc_mean", "acc_std", "acc_date_ci_lo", "acc_date_ci_hi"),
        ("Excluding SMSreg (n=4,335)", "acc_excl_smsreg_mean", "acc_excl_smsreg_std", "acc_excl_smsreg_date_ci_lo", "acc_excl_smsreg_date_ci_hi"),
    ]
    for ax, (title, mcol, scol, lcol, hcol) in zip(axes, panels):
        m18, s18, lo18, hi18 = float(et18[mcol]), float(et18[scol]), float(et18[lcol]), float(et18[hcol])
        m5, s5, lo5, hi5 = float(et500[mcol]), float(et500[scol]), float(et500[lcol]), float(et500[hcol])

        xs = np.array([0, 1])
        means = [m18, m5]
        sds = [s18, s5]
        cols = [C_VERMILION, C_BLUE]
        ax.bar(xs, means, width=0.44, color=cols, edgecolor=C_DARK, linewidth=0.8, alpha=0.88)
        ax.errorbar(xs, means, yerr=sds, fmt="o", color=C_DARK, elinewidth=2.2, capsize=6, label="10-seed mean +/- 1 SD")
        ax.plot([0.30, 0.30], [lo18, hi18], color=C_PURPLE, linewidth=3.4, label="95% date CI")
        ax.plot([1.30, 1.30], [lo5, hi5], color=C_PURPLE, linewidth=3.4)

        y_t18 = max(m18 + s18, hi18) + 2.0
        y_t5 = max(m5 + s5, hi5) + 2.0
        ax.text(0, y_t18, f"{m18:.2f} ± {s18:.2f}%\nCI [{lo18:.1f}, {hi18:.1f}]", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(1, y_t5, f"{m5:.2f} ± {s5:.2f}%\nCI [{lo5:.1f}, {hi5:.1f}]", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(["ET18 (18 trees)\nDo not cite alone", "ET500 (500 trees)\nStable reference"], fontsize=9.2)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(-0.55, 1.58)
        ax.set_ylim(0, 66)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Accuracy (%) — No RFECV, All 172 Features")
    axes[1].legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    fig.suptitle("Tree-Sampling Noise: ET(18) vs. ET(500) (10-seed mean +/- SD)", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "et18_vs_et500_variance.png", out_dir=out_dir)


def fig4_june15_scenarios(ms: pd.DataFrame, r3s: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    row_a = ms[(ms["regime"] == "temporal_le2016") & (ms["window"] == "POOLED_2017_2020") & (ms["model"] == "ET18")].iloc[0]
    row_b = r3s[(r3s["scenario"] == "B_32_non_excl_fams_incl_6_15_2018") & (r3s["model"] == "ET18")].iloc[0]
    row_c = ms[(ms["regime"] == "temporal_le2016") & (ms["window"] == "POOLED_2017_2020_excl_6_15_2018") & (ms["model"] == "ET18")].iloc[0]

    labels = [
        "A: All 38 fams\nincl. 6/15/18 (n=8,921)",
        "B: 32 shared fams\nincl. 6/15/18 (n=8,789)",
        "C: 32 shared fams\nexcl. 6/15/18 (n=8,340)",
    ]
    rows = [row_a, row_b, row_c]
    acc_m = [float(r["acc_mean"]) for r in rows]
    acc_lo = [float(r["acc_mean"]) - float(r["acc_date_ci_lo"]) for r in rows]
    acc_hi = [float(r["acc_date_ci_hi"]) - float(r["acc_mean"]) for r in rows]
    mf1_m = [float(r["mf1_present_mean"]) for r in rows]
    mf1_lo = [float(r["mf1_present_mean"]) - float(r["mf1_present_date_ci_lo"]) for r in rows]
    mf1_hi = [float(r["mf1_present_date_ci_hi"]) - float(r["mf1_present_mean"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, acc_m, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.75, label="Accuracy (%)")
    ax.bar(x + w / 2, mf1_m, width=w, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.75, label="Macro-F1 (%)")
    ax.errorbar(x - w / 2, acc_m, yerr=[acc_lo, acc_hi], fmt="none", ecolor=C_DARK, elinewidth=1.5, capsize=4)
    ax.errorbar(x + w / 2, mf1_m, yerr=[mf1_lo, mf1_hi], fmt="none", ecolor=C_DARK, elinewidth=1.5, capsize=4)

    for xi in x:
        ax.text(xi - w / 2, acc_m[xi] + acc_hi[xi] + 1.0, f"{acc_m[xi]:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        suf = "†" if xi == 2 else ""
        ax.text(xi + w / 2, mf1_m[xi] + mf1_hi[xi] + 1.0, f"{mf1_m[xi]:.2f}%{suf}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.text(0.55, 39.2, "-1.7 pts MF1\n(6 excl. fams out)", ha="center", va="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax.text(1.75, 39.2, "-4.78 pts MF1\n(6/15/18 batch out)", ha="center", va="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.1)
    ax.set_ylim(0, 46)
    ax.set_ylabel("ET(18) Score (%) [95% Date CI]")
    ax.set_title("6/15/2018 Batch Effect on Pooled Accuracy and Macro-F1 (ET18; † = upward CI bias)")
    ax.legend(loc="upper left", fontsize=9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "june15_2018_scenarios.png", out_dir=out_dir)


def fig5_top3_family_share(t3: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    order = [
        ("train_le2016", "Train <=2016\n(n=29,513)"),
        ("random_30pct_seed42", "Random 30%\n(n=11,531)"),
        ("temporal_2017", "2017\n(n=4,668)"),
        ("temporal_2018", "2018\n(n=3,797)"),
        ("temporal_2019_2020", "2019-2020\n(n=456)"),
        ("temporal_POOLED_2017_2020", "Pooled 17-20\n(n=8,921)"),
    ]
    series_defs = [
        ("SMSreg", "SMSreg (Top-3)", C_VERMILION, "#FFFFFF"),
        ("Malap", "Malap (Top-3)", C_BLUE, "#FFFFFF"),
        ("Agent", "Agent (Top-3)", C_GREEN, "#FFFFFF"),
        ("Airpush/StopSMS", "Airpush/StopSMS (Top-3)", C_ORANGE, C_DARK),
        ("Boxer", "Boxer (Top-3)", C_SKY, C_DARK),
        ("MobiDash", "MobiDash (Top-3)", C_PURPLE, "#FFFFFF"),
    ]
    data = {k: [] for k, _, _, _ in series_defs}
    rest = []
    labels = []
    for key, lbl in order:
        r = t3[t3["window"] == key].iloc[0]
        labels.append(lbl)
        fam_shares = {
            str(r["top1_family"]): float(r["top1_share_pct"]),
            str(r["top2_family"]): float(r["top2_share_pct"]),
            str(r["top3_family"]): float(r["top3_share_pct"]),
        }
        top3_total = 0.0
        for fam, _, _, _ in series_defs:
            val = fam_shares.get(fam, 0.0)
            data[fam].append(val)
            top3_total += val
        rest.append(max(0.0, 100.0 - top3_total))

    fig, ax = plt.subplots(figsize=(9.0, 4.7))
    x = np.arange(len(order))
    bottom = np.zeros(len(order), dtype=float)

    for fam, legend_lbl, col, txt_col in series_defs:
        vals = np.array(data[fam], dtype=float)
        ax.bar(x, vals, width=0.58, bottom=bottom, color=col, edgecolor=C_DARK, linewidth=0.6, label=legend_lbl)
        for xi, v in enumerate(vals):
            if v >= 5.0:
                ax.text(xi, bottom[xi] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold")
        bottom = bottom + vals

    re_a = np.array(rest, dtype=float)
    ax.bar(x, re_a, width=0.58, bottom=bottom, color="#E2E8F0", edgecolor=C_DARK, linewidth=0.6, label="All remaining families")
    for xi, v in enumerate(re_a):
        if v >= 5.0:
            ax.text(xi, bottom[xi] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=8.0, color="#475569", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.9)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Window Composition (% of Rows)")
    ax.set_title("Top-3 Family Share Shift Across Training, Random, and Temporal Windows")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "top3_family_shares.png", out_dir=out_dir)


def _pick_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _short_label(label: str, max_len: int = 26) -> str:
    txt = str(label)
    return txt if len(txt) <= max_len else txt[: max_len - 3] + "..."


def fig6_extended_model_comparison(ext_ms: pd.DataFrame, out_dir: Path = RESULTS_FIGURES_DIR) -> None:
    """Plot pooled temporal accuracy and Macro-F1 across extended models/ablations."""
    if ext_ms.empty:
        raise ValueError("extended_metrics_summary.csv is empty")

    model_col = _pick_col(ext_ms, ("model", "model_name", "variant", "name"))
    if model_col is None:
        raise ValueError("extended_metrics_summary.csv is missing a 'model' column")

    df = ext_ms.copy()
    if "regime" in df.columns and (df["regime"] == "temporal_le2016").any():
        df_temp = df[df["regime"] == "temporal_le2016"].copy()
    else:
        df_temp = df.copy()

    if "window" in df_temp.columns and (df_temp["window"] == "POOLED_2017_2020").any():
        pooled = df_temp[df_temp["window"] == "POOLED_2017_2020"].copy()
    elif "window" in df_temp.columns:
        first_win = str(df_temp["window"].iloc[0])
        pooled = df_temp[df_temp["window"] == first_win].copy()
    else:
        pooled = df_temp.copy()

    acc_col = _pick_col(pooled, ("acc_mean", "acc", "accuracy"))
    if acc_col is None:
        raise ValueError("extended_metrics_summary.csv is missing an accuracy column (expected 'acc_mean')")
    mf1_col = _pick_col(pooled, ("mf1_present_mean", "mf1_mean", "mf1_present", "macro_f1"))

    pooled = pooled.drop_duplicates(subset=[model_col]).copy()
    pooled[acc_col] = pd.to_numeric(pooled[acc_col], errors="coerce")
    pooled = pooled.dropna(subset=[acc_col])
    if pooled.empty:
        raise ValueError("No valid accuracy rows found in extended_metrics_summary.csv")

    pooled = pooled.sort_values(acc_col, ascending=True)
    if len(pooled) > 14:
        pooled = pooled.iloc[-14:].copy()

    models = [str(m) for m in pooled[model_col]]
    n_models = len(models)
    y = np.arange(n_models, dtype=float)
    palette = [C_BLUE, C_SKY, C_GREEN, C_ORANGE, C_VERMILION, C_PURPLE, C_GRAY]

    fig_h = max(4.2, 0.44 * n_models + 1.5)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, fig_h), sharey=True)

    acc_vals = pooled[acc_col].to_numpy(dtype=float)
    acc_lo_col = _pick_col(pooled, ("acc_date_ci_lo", "acc_ci_lo"))
    acc_hi_col = _pick_col(pooled, ("acc_date_ci_hi", "acc_ci_hi"))
    acc_sd_col = _pick_col(pooled, ("acc_std",))

    ax0 = axes[0]
    bar_cols = [palette[i % len(palette)] for i in range(n_models)]
    ax0.barh(y, acc_vals, height=0.58, color=bar_cols, edgecolor=C_DARK, linewidth=0.7, alpha=0.90, label="Pooled 2017-2020")

    acc_right_edge = acc_vals.copy()
    if acc_lo_col and acc_hi_col:
        lo_v = pd.to_numeric(pooled[acc_lo_col], errors="coerce").to_numpy(dtype=float)
        hi_v = pd.to_numeric(pooled[acc_hi_col], errors="coerce").to_numpy(dtype=float)
        valid_ci = np.isfinite(lo_v) & np.isfinite(hi_v)
        if valid_ci.any():
            err_lo = np.where(valid_ci, np.maximum(0.0, acc_vals - lo_v), 0.0)
            err_hi = np.where(valid_ci, np.maximum(0.0, hi_v - acc_vals), 0.0)
            ax0.errorbar(acc_vals[valid_ci], y[valid_ci], xerr=[err_lo[valid_ci], err_hi[valid_ci]], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3.5)
            acc_right_edge = np.where(valid_ci, np.maximum(acc_right_edge, hi_v), acc_right_edge)
    elif acc_sd_col:
        sd_v = pd.to_numeric(pooled[acc_sd_col], errors="coerce").to_numpy(dtype=float)
        valid_sd = np.isfinite(sd_v)
        if valid_sd.any():
            ax0.errorbar(acc_vals[valid_sd], y[valid_sd], xerr=sd_v[valid_sd], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3.5)
            acc_right_edge = np.where(valid_sd, np.maximum(acc_right_edge, acc_vals + sd_v), acc_right_edge)

    if "window" in df_temp.columns and (df_temp["window"] == "POOLED_2017_2020_excl_SMSreg").any():
        excl_map = (
            df_temp[df_temp["window"] == "POOLED_2017_2020_excl_SMSreg"]
            .drop_duplicates(subset=[model_col])
            .set_index(model_col)[acc_col]
            .to_dict()
        )
        ex_x, ex_y = [], []
        for yi, m in zip(y, models):
            if m in excl_map and np.isfinite(float(excl_map[m])):
                val = float(excl_map[m])
                ex_x.append(val)
                ex_y.append(yi)
        if ex_x:
            ax0.scatter(ex_x, ex_y, marker="D", s=38, color=C_ORANGE, edgecolor=C_DARK, zorder=5, label="Excl. SMSreg")
            ax0.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
            for yi, val in zip(ex_y, ex_x):
                idx = int(np.where(y == yi)[0][0])
                acc_right_edge[idx] = max(acc_right_edge[idx], val)

    for yi, v, xr in zip(y, acc_vals, acc_right_edge):
        ax0.text(xr + 2.2, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold")

    ax0.set_yticks(y)
    ax0.set_yticklabels([_short_label(m) for m in models], fontsize=8.9)
    ax0.set_xlim(0, max(105.0, float(np.nanmax(acc_right_edge)) + 14.0))
    ax0.set_xlabel("Accuracy (%)")
    ax0.set_title("Pooled Accuracy (95% Date CI)")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    ax1 = axes[1]
    if mf1_col is not None:
        mf1_vals = pd.to_numeric(pooled[mf1_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        ax1.barh(y, mf1_vals, height=0.58, color=C_GREEN, edgecolor=C_DARK, linewidth=0.7, alpha=0.88)
        mf1_right = mf1_vals.copy()
        mf1_lo_col = _pick_col(pooled, ("mf1_present_date_ci_lo", "mf1_ci_lo"))
        mf1_hi_col = _pick_col(pooled, ("mf1_present_date_ci_hi", "mf1_ci_hi"))
        if mf1_lo_col and mf1_hi_col:
            lo_f = pd.to_numeric(pooled[mf1_lo_col], errors="coerce").to_numpy(dtype=float)
            hi_f = pd.to_numeric(pooled[mf1_hi_col], errors="coerce").to_numpy(dtype=float)
            valid_f = np.isfinite(lo_f) & np.isfinite(hi_f)
            if valid_f.any():
                err_lo = np.where(valid_f, np.maximum(0.0, mf1_vals - lo_f), 0.0)
                err_hi = np.where(valid_f, np.maximum(0.0, hi_f - mf1_vals), 0.0)
                ax1.errorbar(mf1_vals[valid_f], y[valid_f], xerr=[err_lo[valid_f], err_hi[valid_f]], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3.5)
                mf1_right = np.where(valid_f, np.maximum(mf1_right, hi_f), mf1_right)
        for yi, v, xr in zip(y, mf1_vals, mf1_right):
            ax1.text(xr + 0.9, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold")
        ax1.set_xlim(0, max(55.0, float(np.nanmax(mf1_right)) + 10.0))
        ax1.set_xlabel("Macro-F1 over Present Families (%)")
        ax1.set_title("Pooled Macro-F1 (95% Date CI)")
    else:
        ax1.text(0.5, 0.5, "Macro-F1 column unavailable", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
        ax1.set_title("Pooled Macro-F1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle("Extended Benchmark: Temporal Model & Ablation Comparison (Pooled 2017-2020)", fontsize=11.5, fontweight="bold", y=1.01)
    save_fig(fig, "extended_model_comparison.png", out_dir=out_dir)


def _select_section(df: pd.DataFrame, keywords: Sequence[str]) -> pd.DataFrame:
    type_col = _pick_col(df, ("record_type", "section", "analysis", "metric_group", "kind", "task"))
    if type_col is None:
        return pd.DataFrame()
    vals = df[type_col].astype(str).str.lower()
    mask = np.zeros(len(df), dtype=bool)
    for kw in keywords:
        mask |= vals.str.contains(kw, na=False)
    return df[mask].copy()


def fig7_extended_calibration_rejection_aut(ext_ra: pd.DataFrame, out_dir: Path = RESULTS_FIGURES_DIR) -> None:
    """Plot extended probability calibration, risk-coverage rejection, and window-weighted AUT."""
    if ext_ra.empty:
        raise ValueError("extended_rejection_aut.csv is empty")

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4))
    palette = [C_BLUE, C_VERMILION, C_GREEN, C_ORANGE, C_PURPLE, C_SKY]

    # Panel 1: Probability Calibration (ECE / NLL)
    ax0 = axes[0]
    cal_df = _select_section(ext_ra, ("cal", "ece", "brier", "nll"))
    if cal_df.empty and "ece" in ext_ra.columns:
        cal_df = ext_ra[ext_ra["ece"].notna()].copy()
    ece_col = _pick_col(cal_df, ("ece", "ece_mean")) if not cal_df.empty else None
    nll_col = _pick_col(cal_df, ("nll", "nll_mean")) if not cal_df.empty else None
    cal_lbl_col = _pick_col(cal_df, ("calibration", "method", "model", "variant")) if not cal_df.empty else None
    if not cal_df.empty and (ece_col or nll_col) and cal_lbl_col:
        if "window" in cal_df.columns and (cal_df["window"] == "POOLED_2017_2020").any():
            cal_plot = cal_df[cal_df["window"] == "POOLED_2017_2020"].copy()
        else:
            cal_plot = cal_df.copy()
        metric_col = ece_col if ece_col is not None else nll_col
        assert metric_col is not None
        cal_plot[metric_col] = pd.to_numeric(cal_plot[metric_col], errors="coerce")
        cal_plot = cal_plot.dropna(subset=[metric_col])
        grp_col = cal_lbl_col
        if "model" in cal_plot.columns and grp_col != "model" and cal_plot["model"].nunique() > 1:
            short_m = cal_plot["model"].astype(str).str.replace("ET500_all172", "ET500", regex=False)
            short_c = (
                cal_plot[grp_col]
                .astype(str)
                .str.replace("TemperatureScaling_2016", "TS16", regex=False)
                .str.replace("OOF_Sigmoid_CV3", "OOF_Sig", regex=False)
                .str.replace("Uncalibrated", "Uncal", regex=False)
            )
            cal_plot["_label"] = short_m + "\n" + short_c
            grp_col = "_label"
        cal_agg = cal_plot.groupby(grp_col, sort=False)[metric_col].mean().reset_index()
        if len(cal_agg) > 6:
            cal_agg = cal_agg.iloc[:6]
        x = np.arange(len(cal_agg))
        vals = cal_agg[metric_col].to_numpy(dtype=float)
        cols = [palette[i % len(palette)] for i in range(len(cal_agg))]
        ax0.bar(x, vals, width=0.56, color=cols, edgecolor=C_DARK, linewidth=0.7)
        for xi, v in zip(x, vals):
            ax0.text(xi, v + max(0.01, 0.03 * float(np.nanmax(vals))), f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax0.set_xticks(x)
        ax0.set_xticklabels([str(s) for s in cal_agg[grp_col]], fontsize=7.6, rotation=28, ha="right")
        ax0.set_ylim(0, max(0.1, float(np.nanmax(vals)) * 1.24))
        ax0.set_ylabel("ECE (lower is better)" if metric_col == ece_col else "NLL (lower is better)")
        ax0.set_title("Probability Calibration")
    else:
        ax0.text(0.5, 0.5, "No calibration rows\nin CSV", ha="center", va="center", transform=ax0.transAxes, color=C_GRAY)
        ax0.set_title("Probability Calibration")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel 2: Risk-Coverage / Abstention Curve
    ax1 = axes[1]
    rej_df = _select_section(ext_ra, ("reject", "risk", "coverage", "aurc"))
    if rej_df.empty and "coverage" in ext_ra.columns:
        rej_df = ext_ra[ext_ra["coverage"].notna()].copy()
    cov_col = _pick_col(rej_df, ("coverage", "target_coverage", "cov")) if not rej_df.empty else None
    racc_col = _pick_col(rej_df, ("retained_acc", "acc", "acc_mean", "accuracy")) if not rej_df.empty else None
    if not rej_df.empty and cov_col and racc_col:
        rej_plot = rej_df.copy()
        if "window" in rej_plot.columns and (rej_plot["window"] == "POOLED_2017_2020").any():
            rej_plot = rej_plot[rej_plot["window"] == "POOLED_2017_2020"].copy()
        rej_plot[cov_col] = pd.to_numeric(rej_plot[cov_col], errors="coerce")
        rej_plot[racc_col] = pd.to_numeric(rej_plot[racc_col], errors="coerce")
        rej_plot = rej_plot.dropna(subset=[cov_col, racc_col])
        if not rej_plot.empty:
            if rej_plot[cov_col].max() <= 1.05:
                rej_plot["_cov_pct"] = rej_plot[cov_col] * 100.0
            else:
                rej_plot["_cov_pct"] = rej_plot[cov_col]
            if rej_plot[racc_col].max() <= 1.05:
                rej_plot["_acc_pct"] = rej_plot[racc_col] * 100.0
            else:
                rej_plot["_acc_pct"] = rej_plot[racc_col]
            series_col = _pick_col(rej_plot, ("model", "calibration", "method", "variant"))
            if series_col is None:
                rej_plot["_series"] = "model"
                series_col = "_series"
            aurc_col = _pick_col(rej_plot, ("aurc",))
            markers = ["o", "s", "^", "D", "v", "P"]
            for idx, (sname, grp) in enumerate(rej_plot.groupby(series_col, sort=False)):
                if idx >= 5:
                    break
                lbl = _short_label(str(sname), 20)
                if aurc_col and grp[aurc_col].notna().any():
                    lbl = f"{lbl} (AURC={float(grp[aurc_col].dropna().iloc[0]):.3f})"
                g = grp.groupby("_cov_pct", as_index=False)["_acc_pct"].mean().sort_values("_cov_pct")
                ax1.plot(
                    g["_cov_pct"],
                    g["_acc_pct"],
                    marker=markers[idx % len(markers)],
                    linewidth=2.0,
                    markersize=5,
                    color=palette[idx % len(palette)],
                    label=lbl,
                )
            ax1.set_xlim(0, 105)
            ax1.set_ylim(0, 102)
            ax1.set_xlabel("Coverage (% Retained)")
            ax1.set_ylabel("Retained Accuracy (%)")
            ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
            ax1.set_title("Risk-Coverage Abstention")
        else:
            ax1.text(0.5, 0.5, "No rejection curve\npoints", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
            ax1.set_title("Risk-Coverage Abstention")
    else:
        ax1.text(0.5, 0.5, "No rejection rows\nin CSV", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
        ax1.set_title("Risk-Coverage Abstention")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 3: Window-Weighted AUT
    ax2 = axes[2]
    aut_df = _select_section(ext_ra, ("aut",))
    if aut_df.empty and _pick_col(ext_ra, ("aut", "aut_acc", "aut_mean")) is not None:
        col_aut = _pick_col(ext_ra, ("aut", "aut_acc", "aut_mean"))
        assert col_aut is not None
        aut_df = ext_ra[ext_ra[col_aut].notna()].copy()
    aut_val_col = _pick_col(aut_df, ("aut_acc", "aut_mean", "aut", "acc", "value")) if not aut_df.empty else None
    if not aut_df.empty and aut_val_col:
        aut_plot = aut_df.copy()
        if "scope" in aut_plot.columns and (aut_plot["scope"] == "all").any():
            aut_plot = aut_plot[aut_plot["scope"] == "all"].copy()
        aut_plot[aut_val_col] = pd.to_numeric(aut_plot[aut_val_col], errors="coerce")
        aut_plot = aut_plot.dropna(subset=[aut_val_col])
        if not aut_plot.empty:
            if aut_plot[aut_val_col].max() <= 1.05:
                aut_plot["_aut_pct"] = aut_plot[aut_val_col] * 100.0
            else:
                aut_plot["_aut_pct"] = aut_plot[aut_val_col]
            x_col = _pick_col(aut_plot, ("model", "scope", "window", "variant"))
            w_col = _pick_col(aut_plot, ("weighting", "aut_weighting", "method"))
            if x_col is None:
                aut_plot["_x"] = "AUT"
                x_col = "_x"
            cats = list(dict.fromkeys(aut_plot[x_col].astype(str)))[:5]
            aut_plot = aut_plot[aut_plot[x_col].astype(str).isin(cats)]
            x = np.arange(len(cats))
            if w_col and aut_plot[w_col].nunique() > 1:
                weights = list(dict.fromkeys(aut_plot[w_col].astype(str)))[:3]
                bar_w = 0.72 / len(weights)
                for wi, wname in enumerate(weights):
                    sub = aut_plot[aut_plot[w_col].astype(str) == wname].groupby(x_col, sort=False)["_aut_pct"].mean()
                    vals = [float(sub.get(c, np.nan)) for c in cats]
                    offs = (wi - (len(weights) - 1) / 2.0) * bar_w
                    ax2.bar(x + offs, vals, width=bar_w, color=palette[wi % len(palette)], edgecolor=C_DARK, linewidth=0.65, label=wname)
                ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
            else:
                sub = aut_plot.groupby(x_col, sort=False)["_aut_pct"].mean()
                vals = [float(sub.get(c, np.nan)) for c in cats]
                ax2.bar(x, vals, width=0.52, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7)
            ax2.set_xticks(x)
            ax2.set_xticklabels([_short_label(c, 15) for c in cats], fontsize=7.8, rotation=24, ha="right")
            vmax = float(np.nanmax(aut_plot["_aut_pct"]))
            ax2.set_ylim(0, max(55.0, vmax * 1.25))
            ax2.set_ylabel("AUT Accuracy (%)")
            ax2.set_title("Area Under Time (AUT, All)")
        else:
            ax2.text(0.5, 0.5, "No valid AUT rows", ha="center", va="center", transform=ax2.transAxes, color=C_GRAY)
            ax2.set_title("Area Under Time (AUT)")
    else:
        ax2.text(0.5, 0.5, "No AUT rows\nin CSV", ha="center", va="center", transform=ax2.transAxes, color=C_GRAY)
        ax2.set_title("Area Under Time (AUT)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Extended Benchmark: Probability Calibration, Risk-Coverage Rejection, and AUT", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "extended_calibration_rejection_aut.png", out_dir=out_dir)


def run_baseline_figures(tables_dir: Path = TABLES_DIR, out_dir: Path = OUT_DIR) -> None:
    ms = pd.read_csv(tables_dir / "metrics_summary.csv")
    fc = pd.read_csv(tables_dir / "family_matched_control_summary.csv")
    dg = pd.read_csv(tables_dir / "date_grouped_control_summary.csv")
    lad = pd.read_csv(tables_dir / "dedup_decomposition_ladder.csv")
    r3e = pd.read_csv(tables_dir / "et18_vs_et500.csv")
    r3s = pd.read_csv(tables_dir / "june15_2018_scenarios.csv")
    t3 = pd.read_csv(tables_dir / "top_family_shares.csv")

    fig1_et18_regimes(ms, out_dir=out_dir)
    fig2_dedup_ladder(ms, fc, dg, lad, out_dir=out_dir)
    fig3_et18_vs_et500(r3e, out_dir=out_dir)
    fig4_june15_scenarios(ms, r3s, out_dir=out_dir)
    fig5_top3_family_share(t3, out_dir=out_dir)


def run_extended_figures(
    tables_dir: Path = TABLES_DIR,
    out_dir: Path = RESULTS_FIGURES_DIR,
    *,
    require: bool = True,
) -> bool:
    ext_ms_path = tables_dir / "extended_metrics_summary.csv"
    ext_ra_path = tables_dir / "extended_rejection_aut.csv"
    missing = [str(p) for p in (ext_ms_path, ext_ra_path) if not p.exists()]
    if missing:
        if require:
            raise FileNotFoundError(f"Extended figure inputs missing: {', '.join(missing)}")
        print(
            "Notice: skipping extended figures because extended CSVs are not present "
            f"({', '.join(Path(m).name for m in missing)})."
        )
        return False

    ext_ms = pd.read_csv(ext_ms_path)
    ext_ra = pd.read_csv(ext_ra_path)
    fig6_extended_model_comparison(ext_ms, out_dir=out_dir)
    fig7_extended_calibration_rejection_aut(ext_ra, out_dir=out_dir)
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate FAMDrift baseline and extended benchmark summary figures from CSV tables.",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "extended", "all"),
        default="all",
        help="Figure set to generate: baseline (docs/figures), extended (results/figures), or all (default).",
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    tables_dir: Path = TABLES_DIR,
    docs_out_dir: Path = OUT_DIR,
    results_out_dir: Path = RESULTS_FIGURES_DIR,
) -> None:
    args = parse_args(argv)
    apply_style()
    if args.mode in ("baseline", "all"):
        run_baseline_figures(tables_dir=tables_dir, out_dir=docs_out_dir)
    if args.mode in ("extended", "all"):
        run_extended_figures(
            tables_dir=tables_dir,
            out_dir=results_out_dir,
            require=(args.mode == "extended"),
        )


if __name__ == "__main__":
    main()

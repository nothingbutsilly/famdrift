"""Generate concise, colorblind-safe summary figures for README.md from existing CSVs only.

Usage:
    python src/make_figures.py
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = BASE_DIR / "results" / "tables"
OUT_DIR = BASE_DIR / "docs" / "figures"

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


def save_fig(fig: plt.Figure, filename: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.18)
    plt.close(fig)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {out_path.relative_to(BASE_DIR)} ({out_path.stat().st_size} bytes, {size_kb:.1f} KB)")
    if out_path.stat().st_size >= 300 * 1024:
        raise ValueError(f"{filename} exceeds 300 KB ({size_kb:.1f} KB)")


def fig1_et18_regimes(ms: pd.DataFrame) -> None:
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
    save_fig(fig, "accuracy_across_splits.png")


def fig2_dedup_ladder(ms: pd.DataFrame, fc: pd.DataFrame, dg: pd.DataFrame, lad: pd.DataFrame) -> None:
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
    save_fig(fig, "dedup_gap_decomposition.png")


def fig3_et18_vs_et500(r3e: pd.DataFrame) -> None:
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
    save_fig(fig, "et18_vs_et500_variance.png")


def fig4_june15_scenarios(ms: pd.DataFrame, r3s: pd.DataFrame) -> None:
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
    save_fig(fig, "june15_2018_scenarios.png")


def fig5_top3_family_share(t3: pd.DataFrame) -> None:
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
    save_fig(fig, "top3_family_shares.png")


def main() -> None:
    apply_style()
    ms = pd.read_csv(TABLES_DIR / "metrics_summary.csv")
    fc = pd.read_csv(TABLES_DIR / "family_matched_control_summary.csv")
    dg = pd.read_csv(TABLES_DIR / "date_grouped_control_summary.csv")
    lad = pd.read_csv(TABLES_DIR / "dedup_decomposition_ladder.csv")
    r3e = pd.read_csv(TABLES_DIR / "et18_vs_et500.csv")
    r3s = pd.read_csv(TABLES_DIR / "june15_2018_scenarios.csv")
    t3 = pd.read_csv(TABLES_DIR / "top_family_shares.csv")

    fig1_et18_regimes(ms)
    fig2_dedup_ladder(ms, fc, dg, lad)
    fig3_et18_vs_et500(r3e)
    fig4_june15_scenarios(ms, r3s)
    fig5_top3_family_share(t3)


if __name__ == "__main__":
    main()

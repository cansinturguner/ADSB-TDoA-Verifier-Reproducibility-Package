#!/usr/bin/env python3
"""Figures for the manuscript, built only from saved reports. The clock figure
reads reports/clock/clock_check_dev.json (development subsets 3-6).
Output: figures/*.pdf

Each verifier keeps one colour, marker and line style in every figure, so the
figures stay readable in greyscale and for colour-vision deficiency.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
PDF_META = {"Author": "Cansin Turguner", "Creator": "Cansin Turguner", "Producer": "Cansin Turguner"}
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {  # fixed per verifier
    "deepsets_mean":        ("DeepSets (L1)",        "#257de0", "o", "-"),
    "set_transformer_mean": ("Set Transformer (L2)", "#f47230", "s", "-"),
    "B2b_pos_glrt":         ("Position GLRT (B2b)",  "#00b894", "^", "--"),
    "B4_huber":             ("Huber (B4)",           "#f2a600", "v", "--"),
    "B_RF_mad":             ("MAD (B_RF)",           "#ee7fac", "D", ":"),
    "B6_gbt":               ("Boosted trees (B6)",   "#008a17", "P", "-."),
    "B2_chi2":              ("Chi-square (B2)",      "#6a4ce2", "X", "--"),
    "B5r_baege_robust":     ("B5r (robust var.)",    "#ec4647", "h", ":"),
    "B5_baege":             ("B5 (Baege et al.)",    "#9c9c9c", "*", ":"),
}
STRATA = ["2", "3", "4", "5-6", "7+"]
plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "pdf.fonttype": 42,
})


def legend_below(fig, handles, labels, ncol=4):
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.02), fontsize=7)


def fig_tpr_vs_offset(r):
    """TPR at FAR 1% against offset, one panel per receiver stratum (test, pooled)."""
    keys = ["deepsets_mean", "set_transformer_mean", "B2b_pos_glrt", "B4_huber", "B_RF_mad", "B6_gbt"]
    offs = [100, 300, 1000, 3000, 10000]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.2), sharey=True)
    for s, ax in enumerate(axes):
        for k in keys:
            lab, col, mk, ls = STYLE[k]
            y = [r["a0"][f"{d}_0.01"][k][s]["tpr"] for d in offs]
            lo = [r["a0"][f"{d}_0.01"][k][s]["ci95"][0] for d in offs]
            hi = [r["a0"][f"{d}_0.01"][k][s]["ci95"][1] for d in offs]
            ax.fill_between(offs, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(offs, y, color=col, marker=mk, ls=ls, label=lab)
        ax.set_xscale("log")
        ax.set_xticks([100, 1000, 10000], ["0.1", "1", "10"])
        ax.set_title(f"{STRATA[s]} receivers", fontsize=8, color=TEXT)
        ax.set_xlabel("Offset (km)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("TPR at FAR 1%")
    h, l = axes[0].get_legend_handles_labels()
    legend_below(fig, h, l, ncol=6)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "fig_tpr_offset.pdf", bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)


def fig_far_strata(r):
    """Realised FAR per stratum on both test subsets: per-stratum vs one global threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    x = np.arange(len(STRATA))
    for ax, sub in zip(axes, ("7", "8")):
        for k, key in (("deepsets_seed0", "deepsets_mean"), ("B2_chi2", "B2_chi2"), ("B_RF_mad", "B_RF_mad")):
            lab, col, mk, _ = STYLE[key]
            lab = lab.replace(" (L1)", " (seed 0)")
            m = [v if v is not None else np.nan for v in r["far"][sub]["mondrian_0.01"][k]["per_stratum"]]
            g = [v if v is not None else np.nan for v in r["far"][sub]["global_0.01"][k]["per_stratum"]]
            ax.plot(x, np.array(m) * 100, color=col, marker=mk, ls="-", label=f"{lab}, per-stratum")
            ax.plot(x, np.array(g) * 100, color=col, marker=mk, ls=":", mfc="white", label=f"{lab}, global")
        ax.axhline(1.0, color=TEXT2, lw=1.0, ls="-.", label="Target FAR 1%")
        ax.set_xticks(x, STRATA)
        ax.set_xlabel("Receivers per report")
        ax.set_title(f"Test subset {sub}", fontsize=8, color=TEXT)
    axes[0].set_ylabel("Realised FAR (%)")
    h, l = axes[0].get_legend_handles_labels()
    legend_below(fig, h, l, ncol=4)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(OUT / "fig_far_strata.pdf", bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)


def fig_adaptive(r):
    """Detection under the detector-aware attacker (A3), per stratum, d_min 1 km and 3 km."""
    keys = [("deepsets_seed0", "deepsets_mean"), ("set_transformer_seed0", "set_transformer_mean"),
            ("B2b_pos_glrt", "B2b_pos_glrt"), ("B4_huber", "B4_huber"), ("B_RF_mad", "B_RF_mad"), ("B6_gbt", "B6_gbt")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    x = np.arange(len(STRATA))
    for ax, dmin in zip(axes, ("1000", "3000")):
        for k, key in keys:
            lab, col, mk, ls = STYLE[key]
            lab = lab.replace(" (L1)", " (seed 0)").replace(" (L2)", " (seed 0)")
            row = r["a3"][f"{k}_{dmin}"]
            y = np.array([c["tpr"] for c in row])
            lo = np.array([c["ci95"][0] for c in row])
            hi = np.array([c["ci95"][1] for c in row])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col, marker=mk, ls=ls, capsize=2, elinewidth=0.8,
                        label=lab)
        ax.set_xticks(x, STRATA)
        ax.set_xlabel("Receivers per report")
        ax.set_title(f"Detector-aware attacker, claim at least {int(dmin) // 1000} km away", fontsize=8, color=TEXT)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("TPR at FAR 1%")
    h, l = axes[0].get_legend_handles_labels()
    legend_below(fig, h, l, ncol=6)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "fig_adaptive.pdf", bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)


def fig_track(r, width=7.2, ncol=6, fname="fig_track.pdf"):
    """Track-level detection (2-min segments) for the stationary transmitter and segment offsets."""
    keys = ["B5_baege", "B5r_baege_robust", "B2b_pos_glrt", "B6_gbt", "deepsets_mean", "set_transformer_mean"]
    attacks = [("A1T", "Stationary\ntransmitter"), ("A0_300", "Offset\n300 m"), ("A0_1000", "Offset\n1 km"),
               ("A0_3000", "Offset\n3 km")]
    fig, ax = plt.subplots(figsize=(width, 2.4 if width < 5 else 2.3))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        lab, col, _, _ = STYLE[k]
        y = [r["track"][a][k] for a, _ in attacks]
        xs = np.arange(len(attacks)) + (i - (len(keys) - 1) / 2) * w
        ax.bar(xs, y, width=w * 0.9, color=col, edgecolor="white", linewidth=0.8, label=lab,
               hatch="///" if k == "B5_baege" else None)
        if k == "B5_baege":
            for xi, yi in zip(xs, y):
                ax.text(xi, yi + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=6, color=TEXT2, rotation=90)
    ax.set_xticks(np.arange(len(attacks)), [t for _, t in attacks])
    ax.set_ylabel("Segment TPR at FAR 1%")
    ax.set_ylim(0, 1.0)
    h, l = ax.get_legend_handles_labels()
    legend_below(fig, h, l, ncol=ncol)
    fig.tight_layout(rect=(0, 0.1 if ncol >= 6 else 0.22, 1, 1))
    fig.savefig(OUT / fname, bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)


def fig_stress(r, width=7.2, ncol=4, fname="fig_stress.pdf"):
    """False-alarm rate with 5% of receivers corrupted (benign reports; nominal 1%)."""
    keys = ["B2_chi2", "B2b_pos_glrt", "B4_huber", "B_RF_mad", "B6_gbt", "deepsets_mean", "set_transformer_mean"]
    kinds = [("drift", "500-ns drift"), ("integer_second", "Whole-second jump"), ("position", "500-m position error")]
    if width < 5:
        kinds = [(k, l.replace(" ", "\n", 1)) for k, l in kinds]
    fig, ax = plt.subplots(figsize=(width, 2.4 if width < 5 else 2.3))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        lab, col, _, _ = STYLE[k]
        y = [r["stress"][kd]["far"][k] * 100 for kd, _ in kinds]
        xs = np.arange(len(kinds)) + (i - (len(keys) - 1) / 2) * w
        ax.bar(xs, y, width=w * 0.9, color=col, edgecolor="white", linewidth=0.8, label=lab)
    ax.axhline(1.0, color=TEXT2, lw=1.0, ls="-.", label="Nominal FAR 1%")
    ax.set_xlim(-0.5, len(kinds) - 0.5)
    ax.set_xticks(np.arange(len(kinds)), [t for _, t in kinds])
    ax.set_ylabel("FAR (%)")
    h, l = ax.get_legend_handles_labels()
    legend_below(fig, h, l, ncol=ncol)
    fig.tight_layout(rect=(0, 0.16 if ncol >= 4 else 0.3, 1, 1))
    fig.savefig(OUT / fname, bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)


def fig_clock_days():
    """Receiver offsets measured directly on four development hours (offset minus the receiver's median).

    Reads reports/clock/clock_check_dev.json, written by scripts/run_clock_check.py.
    """
    c = json.load(open(ROOT / "reports" / "clock" / "clock_check_dev.json"))
    days = [str(n) for n in c["subsets"]]
    common = c["common_receivers"]
    X = np.array([[c["direct"][k][rid]["hour_ns"] for k in days] for rid in common])
    D = X - np.median(X, axis=1, keepdims=True)          # deviation from the receiver's own median
    order = np.argsort(D.max(1) - D.min(1))
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    marks = {"3": ("o", "#257de0"), "4": ("s", "#f47230"), "5": ("^", "#00b894"), "6": ("D", "#ee7fac")}
    for j, k in enumerate(days):
        mk, col = marks[k]
        ax.plot(np.arange(len(common)), D[order, j], ls="none", marker=mk, color=col,
                label=f"subset {k}", mec="white", mew=0.5)
    ax.set_xticks(np.arange(len(common)), [common[i] for i in order], rotation=90, fontsize=6)
    ax.set_xlabel("Receiver (sorted by spread across days)")
    ax.set_ylabel("Offset minus receiver median (ns)")
    ax.legend(ncol=4, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_clock_days.pdf", bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)
    spread = D.max(1) - D.min(1)
    return {"receivers": len(common), "spread_median_ns": float(np.median(spread)),
            "spread_q90_ns": float(np.quantile(spread, 0.9)), "spread_max_ns": float(spread.max())}


if __name__ == "__main__":
    r = json.load(open(ROOT / "reports" / "test" / "test_results.json"))
    fig_tpr_vs_offset(r)
    fig_far_strata(r)
    fig_adaptive(r)
    fig_track(r)
    fig_stress(r)
    fig_track(r, width=3.5, ncol=2, fname="fig_track_col.pdf")
    fig_stress(r, width=3.5, ncol=2, fname="fig_stress_col.pdf")
    info = fig_clock_days()
    (OUT / "fig_clock_days.json").write_text(json.dumps(info, indent=2))
    print("figures written", sorted(p.name for p in OUT.glob("*.pdf")), info)

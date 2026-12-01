#!/usr/bin/env python3
"""System figure: position verification as a service of a crowdsourced IoT sensor network."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
PDF_META = {"Author": "Cansin Turguner", "Creator": "Cansin Turguner", "Producer": "Cansin Turguner"}
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})

INK = "#222222"
MUTED = "#6b6b6b"
FIELD = "#eef3fb"
SERVER = "#f4f4f4"
STEP = "#ffffff"
ATTACK = "#c0392b"
ACCENT = "#2f6db5"


def box(ax, x, y, w, h, title, body, fc=STEP, ec=INK, lw=0.8, ls="-", tcolor=INK, note=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    nt = title.count("\n") + 1
    ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontweight="bold", color=tcolor, fontsize=6.8,
            linespacing=1.1)
    ax.text(x + w / 2, y + h - 1.4 - 3.3 * nt - 0.8, body, ha="center", va="top", color=INK, fontsize=6.0,
            linespacing=1.22)
    if note:
        ax.text(x + w / 2, y - 1.2, note, ha="center", va="top", color=MUTED, fontsize=5.8, style="italic")


def arrow(ax, p, q, color=INK, ls="-", label=None, lpos=0.5, loff=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if label:
        x = p[0] + (q[0] - p[0]) * lpos
        y = p[1] + (q[1] - p[1]) * lpos + loff
        ax.text(x, y, label, ha="center", va="bottom", color=MUTED, fontsize=5.8)


def main():
    fig, ax = plt.subplots(figsize=(7.16, 2.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(-3.5, 31)
    ax.axis("off")

    # field side
    ax.add_patch(FancyBboxPatch((0.3, -2.2), 32.4, 32.4, boxstyle="round,pad=0.2,rounding_size=1.5",
                                fc=FIELD, ec="none"))
    ax.text(1.2, 29.6, "Field", ha="left", va="top", color=ACCENT, fontweight="bold", fontsize=7)
    box(ax, 1.4, 13.5, 13.0, 13.0, "Aircraft", "ADS-B report:\nidentity and\nposition; no\nauthentication")
    box(ax, 1.4, -0.5, 13.0, 11.5, "Attacker", "false position\nclaim or a ghost\nsignal",
        ec=ATTACK, ls="--", tcolor=ATTACK)
    box(ax, 18.6, 3.0, 13.2, 23.5, "Crowdsourced\nreceivers",
        "low-cost, run by\nvolunteers; only a\nfew are GPS-\nsynchronised; the\nset of receivers\nchanges with\neach message")
    arrow(ax, (14.7, 20.5), (18.3, 20.5), label="1090\nMHz", lpos=0.5, loff=0.5)
    arrow(ax, (14.7, 5.0), (18.3, 9.0), color=ATTACK, ls="--")

    # server side
    ax.add_patch(FancyBboxPatch((35.0, -2.2), 64.7, 32.4, boxstyle="round,pad=0.2,rounding_size=1.5",
                                fc=SERVER, ec="none"))
    ax.text(36.0, 29.6, "Central server: position verification service", ha="left", va="top", color=ACCENT,
            fontweight="bold", fontsize=7)
    arrow(ax, (32.1, 14.8), (36.6, 14.8), label="arrival\ntimes", lpos=0.5, loff=0.6)

    w, h, y = 13.6, 21.5, 3.0
    xs = [37.0, 52.8, 68.6, 84.4]
    box(ax, xs[0], y, w, h, "Clock\ncalibration",
        "rolling, causal and\nreference-free;\noffset-only fit on\nthe last 15 min of\nall traffic", note="Sec. IV-D")
    box(ax, xs[1], y, w, h, "Verifiers",
        "analytic tests\n(chi-square, GLRT,\n...) and a learned\nset verifier\n(DeepSets); one\nscore per report",
        note="Sec. V-A, V-B")
    box(ax, xs[2], y, w, h, "Thresholds",
        "split-conformal,\nper receiver count;\nfalse-alarm rate\nfixed at 1%", note="Sec. V-D")
    box(ax, xs[3], y, w, h, "Decision",
        "flag per report;\nevidence pooled\nover 2-min track\nsegments for\noperators and\ndata users", note="Sec. V-E")
    for a, b2 in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w + 0.35, y + h / 2), (b2 - 0.35, y + h / 2))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_system.pdf", bbox_inches="tight", metadata=PDF_META, pad_inches=0.02)
    print("written", OUT / "fig_system.pdf")


if __name__ == "__main__":
    main()

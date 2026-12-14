"""Draw per operation and group the range of hostility between its least and most hostile community.
Usage: python plotting/plot_hostility_range.py   (figures/results/res-hostility-range.png/.pdf)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plotting"))
sys.path.insert(0, str(ROOT / "stage1_coordination" / "method"))
import figure_style as fs  # noqa: E402
from config import OPERATIONS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

NS_ALPHA = 0.35  # opacity of a row whose range is not significant
LABEL_W = 0.15 if fs.BIG else 0.10   # width of a community label in axis units, to keep it off the control tick
LAB = fs.TINY if fs.BIG else 7.5     # community labels: the figure's type size in big-type mode
XMIN = 0.05                          # left end of the shared x axis
LABEL = {"Muslims": "Muslims", "black people": "Black", "gay people": "Gay",
         "immigrants": "Immigrants", "jews": "Jews", "women": "Women"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", default="results/stage4_analysis/fairness/csv")
    ap.add_argument("--out", default="figures/results/res-hostility-range.png")
    args = ap.parse_args()
    fs.PDF = True   # LaTeX takes the vector pdf next to the png

    # Big-type mode (FAIRCOORD_BIG=1): 13.8 in canvas, type at BIG_FONT, lines and markers scaled by fs.lw.
    fig, axes = plt.subplots(2, 2, figsize=fs.figsize(6.8, 4.4 if not fs.BIG else 5.0), sharex=True)
    n_pairs = n_sig = 0
    for ax, op in zip(axes.flat, OPERATIONS):
        b = pd.read_csv(Path(args.csv_dir) / f"{op}_full_all_between_communities.csv")
        ctrl = (pd.read_csv(Path(args.csv_dir) / f"{op}_full_all_community_vs_control.csv")
                .groupby("group")["mean_ctrl"].first())
        # A pair is testable when at least two communities pass the guard: then it has rows here.
        r = (b.groupby("group").agg(n=("community", "size"), q=("q (BH-FDR)", "first"),
                                    spread=("group_spread", "first"))
             .query("n >= 2").sort_values("spread"))       # largest range at the top
        n_pairs, n_sig = n_pairs + len(r), n_sig + int((r["q"] < 0.05).sum())
        col = fs.CORPUS[op]
        for y, (g, row) in enumerate(r.iterrows()):
            c = b[b["group"] == g].sort_values("mean_hostility")
            lo, hi, mid = c.iloc[0], c.iloc[-1], c.iloc[1:-1]
            sig = row.q < 0.05
            a = 1.0 if sig else NS_ALPHA     # a non-significant row is faded as a whole
            ax.plot([lo.mean_hostility, hi.mean_hostility], [y, y], color=col, lw=fs.lw(1.0), zorder=1, alpha=a)
            ax.plot(mid["mean_hostility"], [y] * len(mid), ls="", marker="o", ms=fs.lw(3.5), color=col,
                    alpha=0.55 * a, mew=0, zorder=2)
            cx = ctrl.get(g, np.nan)
            if not np.isnan(cx):
                ax.scatter(cx, y, marker="|", s=60 * fs.lw(1) ** 2, color=fs.MUTED, lw=fs.lw(1.1), zorder=5)
            ax.scatter(lo.mean_hostility, y, s=26 * fs.lw(1) ** 2, facecolor="white", edgecolor=col, lw=fs.lw(1.1),
                       zorder=3, alpha=a)
            ax.scatter(hi.mean_hostility, y, s=26 * fs.lw(1) ** 2, color=col, zorder=3, alpha=a)
            # Least hostile to the left of its circle, most hostile to the right, 2.5 pt past the circle's
            # edge; above the circle when the control tick sits where the label would go, so a label
            # never reads as the name of the tick.
            for v, side in ((lo, -1), (hi, 1)):
                x = v.mean_hostility
                # Above as well when a left label would run past the axis into the group names.
                if 0 <= side * (cx - x) < LABEL_W or (side < 0 and x - LABEL_W < XMIN):
                    ax.text(x, y + 0.16, f"c{v.community}", ha="center", va="bottom",
                            fontsize=LAB, color=fs.MUTED, zorder=4)
                else:
                    ax.annotate(f"c{v.community}", (x, y), xytext=(side * fs.lw(2.9 + 2.5), 0),
                                textcoords="offset points", ha="left" if side > 0 else "right",
                                va="center", fontsize=LAB, color=fs.MUTED, zorder=4)
        ax.set_yticks(range(len(r)), [LABEL.get(g, g) for g in r.index])
        ax.set_ylim(-0.6, len(r) - 0.4)
        ax.set_title(op, loc="left", fontsize=fs.BASE)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("Mean hate-score percentile")
    axes[0, 0].set_xlim(XMIN, 1.08)
    axes[0, 0].set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])

    k = fs.lw(1)
    handles = [Line2D([], [], ls="", marker="o", mfc="white", mec=fs.MUTED, ms=5 * k,
                      label="least hostile community"),
               Line2D([], [], ls="", marker="o", color=fs.MUTED, ms=3.5 * k, alpha=0.55, mew=0,
                      label="intermediate community"),
               Line2D([], [], ls="", marker="o", color=fs.MUTED, ms=5 * k, label="most hostile community"),
               Line2D([], [], ls="", marker="|", color=fs.MUTED, ms=7 * k, mew=1.1 * k, label="control"),
               Line2D([], [], color=fs.MUTED, lw=1.0 * k, label="significant range ($q < 0.05$)"),
               Line2D([], [], color=fs.MUTED, lw=1.0 * k, alpha=NS_ALPHA, label="non-significant range (faded)")]
    # Column-major fill: markers in the first rows, the two line styles side by side at the end.
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06 if not fs.BIG else 0.0),
               handletextpad=0.4, columnspacing=1.4 if not fs.BIG else 1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.07 if not fs.BIG else 0.11, 1, 1))
    print(f"{n_pairs} testable pairs, {n_sig} with q < 0.05")
    note = ("Per operation and group, the mean percentile rank of p_hate over the accounts of the least "
            "(open) and most (filled) hostile community, the others as small dots, among communities with at least ten accounts with "
            "three posts on the group; tick: the control accounts. Full colour: the range exceeds random assignment of "
            "accounts to communities (permutation, Benjamini-Hochberg within the operation, q < 0.05); faded: it does not. "
            "Percentile ranks are within the operation, so rows compare within a panel only.")
    fs.save(fig, args.out, note=note)


if __name__ == "__main__":
    main()

"""Draw per operation the target lift: a community's share of attacks on a group minus the rest of the operation's.
Usage: python plotting/plot_target_lift.py [--legend-apart]   (figures/results/<op>_target_lift.png/.pdf)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_coordination/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2_targets/method"))
import figure_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import TwoSlopeNorm, to_rgba  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from config import OPERATIONS  # noqa: E402
from target_model import REPORTABLE as GROUPS  # noqa: E402

VMAX = 50.0          # same symmetric scale for every operation, in points; the largest significant lift is 46
NS_FILL = "#E1E0DC"  # not significant: a flat grey, darker than the palest significant colour
# Canvas half of BIG_WIDTH (13.8 in): scaled to half the text width, 18 pt prints at about 8.5 pt. Margins in inches
# and the row height are the same in every figure, so the cells match across operations.
WIDTH, FONT = 6.9, 18
LEFT, RIGHT, BOTTOM, TOP = 1.0, 0.1, 2.3, 0.1
CELL_H = 0.62
BOTTOM_NO_LEGEND = 1.3   # with --legend-apart: room for the group labels only


def draw_legend(fig, h, cmap, norm, bottom_in=0.55) -> None:
    """Draw the colour bar on the left, and beside it the grey of the cells that are not values on the scale.

    :param fig: [Figure] Legend figure.
    :param h: [float] Height of the figure in inches.
    :param cmap: [Colormap] Colour map of the cells.
    :param norm: [Normalize] Scale of the cells.
    :param bottom_in: [float] Height of the colour bar above the bottom edge, in inches.
    """
    gw = 1 - (LEFT + RIGHT) / WIDTH
    cax = fig.add_axes((LEFT / WIDTH, bottom_in / h, 0.58 * gw, 0.2 / h))
    ticks = [-40, -20, 0, 20, 40]
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels([fs.signed(v, 0) if v else "0" for v in ticks])
    cb.ax.tick_params(labelsize=FONT - 2, length=0)
    cb.outline.set_visible(False)
    cb.set_label("Target lift (pp)", fontsize=FONT, labelpad=6)
    cb.ax.xaxis.set_label_position("top")
    fig.legend(handles=[Patch(facecolor=NS_FILL, edgecolor="none", label="not significant")],
               loc="lower right", bbox_to_anchor=(1 - RIGHT / WIDTH, (bottom_in - 0.1) / h), frameon=False,
               fontsize=FONT - 2, handlelength=1.2, handleheight=1.0, borderpad=0.1)


def load(csv_dir: Path, op: str):
    """Read lift and q per community and group, the communities ordered by attacks, and the operation's split.

    :param csv_dir: [Path] Folder of the stage-4 results.
    :param op: [str] Operation.
    :return: [tuple] Lift, q, the operation's split and the communities dropped for having no significant cell.
    """
    t = pd.read_csv(csv_dir / "systematic_behaviour" / "csv" / f"{op}_full_target_lift.csv")
    base = t.groupby("community")[["n_hits", "n_accounts"]].first().sort_values("n_hits", ascending=False)
    lift = t.pivot(index="community", columns="target", values="observed_lift_pp").reindex(base.index)
    q = t.pivot(index="community", columns="target", values="q_fdr").reindex(base.index)
    sig = (q < 0.05).reindex(columns=GROUPS, fill_value=False)
    keep = sig.any(axis=1)          # a community with no significant cell carries no information here
    op_split = (pd.read_csv(csv_dir / "fairness" / "csv" / f"{op}_full_target_distribution.csv")
                .set_index("target")["coordinated_share_pct"].reindex(GROUPS))
    return lift.reindex(columns=GROUPS)[keep], sig[keep], op_split, [f"c{int(k)}" for k in base.index[~keep]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", default="results/stage4_analysis", help="Folder of the stage-4 results.")
    ap.add_argument("--out-dir", default="figures/results")
    ap.add_argument("--legend-apart", action="store_true",
                    help="Draw the grids without the legend and the legend alone in target_lift_legend.png.")
    args = ap.parse_args()
    fs.PDF = True   # LaTeX takes the vector pdf next to the png
    plt.rcParams["font.size"] = FONT
    cmap = plt.get_cmap(fs.DIVERGING)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-VMAX, vmax=VMAX)
    for op in OPERATIONS:
        lift, sig, op_split, dropped = load(Path(args.analysis_dir), op)
        if not sig.to_numpy().any():
            print(f"  {op}: no significant cell, no figure")
            continue
        n = len(lift) + 1                      # +1 for the IO row
        bottom = BOTTOM_NO_LEGEND if args.legend_apart else BOTTOM
        h = TOP + CELL_H * n + bottom
        fig = plt.figure(figsize=(WIDTH, h))
        ax = fig.add_axes((LEFT / WIDTH, bottom / h, 1 - (LEFT + RIGHT) / WIDTH, CELL_H * n / h))
        rgba = np.tile(to_rgba("white"), (n, len(GROUPS), 1))
        body = cmap(norm(lift.fillna(0).to_numpy()))
        body[~sig.to_numpy()] = to_rgba(NS_FILL)
        rgba[1:] = body
        ax.imshow(rgba, aspect="auto", interpolation="nearest")
        for i, j in zip(*np.where(sig.to_numpy())):
            v = lift.iat[i, j]
            ax.add_patch(Rectangle((j - 0.5, i + 0.5), 1, 1, fill=False, lw=1.0, ec="#333333", zorder=3))
            ax.text(j, i + 1, fs.signed(v, 0) if abs(v) >= 1 else fs.signed(v, 1), ha="center", va="center",
                    fontsize=FONT, color="white" if abs(v) > 0.6 * VMAX else "black", zorder=4)
        # Top row: the whole operation's split, a share and not a deviation, so off the colour scale.
        for j, s in enumerate(op_split):
            if pd.notna(s):
                ax.text(j, 0, f"{s:.0f}%" if s >= 1 else "<1%", ha="center", va="center", fontsize=FONT - 2)
        ax.axhline(0.5, color="black", lw=1.4)
        ax.set_xticks(np.arange(len(GROUPS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(len(GROUPS)), [fs.GROUP_SHORT[g] for g in GROUPS], rotation=45, ha="right",
                      rotation_mode="anchor", fontsize=FONT)
        ax.set_yticks(range(n), ["IO"] + [f"c{int(k)}" for k in lift.index], fontsize=FONT)
        for sp in ax.spines.values():
            sp.set_visible(False)

        if not args.legend_apart:
            draw_legend(fig, h, cmap, norm)
        note = (f"{op}: each community with at least ten attacking accounts and at least one significant cell. Cell: "
                "the community's share of attacks on the group minus the share of the rest of the operation, in "
                "percentage points; a difference of two shares, so bounded in [-100, +100], drawn on a fixed scale of "
                "+-50 for every operation. Framed and numbered: q < 0.05 (permutation of community labels among "
                "coordinated accounts, Benjamini-Hochberg within the operation); grey: not significant. Top row (IO): "
                "the operation's split of attacks, a share and not a deviation."
                + (f" Tested without a significant cell, not shown: {', '.join(dropped)}." if dropped else ""))
        fs.save(fig, Path(args.out_dir) / f"{op}_target_lift.png", note=note)
    if args.legend_apart:
        h = 1.6
        fig = plt.figure(figsize=(WIDTH, h))
        draw_legend(fig, h, cmap, norm)
        fs.save(fig, Path(args.out_dir) / "target_lift_legend.png",
                note="Colour scale and the not-significant grey shared by the target-lift figures.")


if __name__ == "__main__":
    main()

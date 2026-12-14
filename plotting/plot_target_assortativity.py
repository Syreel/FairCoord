"""Draw per operation the target assortativity of each community and group, as its excess over the null mean.
Usage: python plotting/plot_target_assortativity.py [--legend-apart]   (<op>_target_assortativity)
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

VMAX = 0.6            # same symmetric scale for every operation; the largest significant excess is 0.51
NS_FILL = "#E1E0DC"   # tested, not significant
HATCH_EC = "#8C8C8C"  # not testable
# Canvas half of BIG_WIDTH (13.8 in): scaled to half the text width, 18 pt prints at about 8.5 pt.
WIDTH, FONT = 6.9, 18
LEFT, RIGHT, BOTTOM, TOP = 1.0, 0.1, 2.3, 0.1    # margins in inches, the same in every figure
CELL_H = 0.62                                    # row height in inches, so cells match across the four figures
BOTTOM_NO_LEGEND = 1.3   # with --legend-apart: room for the group labels only


def draw_legend(fig, h, cmap, norm, bottom_in=0.55) -> None:
    """Draw the colour bar on the left, and beside it the two states that are not values on the scale.

    :param fig: [Figure] Legend figure.
    :param h: [float] Height of the figure in inches.
    :param cmap: [Colormap] Colour map of the cells.
    :param norm: [Normalize] Scale of the cells.
    :param bottom_in: [float] Height of the colour bar above the bottom edge, in inches.
    """
    gw = 1 - (LEFT + RIGHT) / WIDTH
    cax = fig.add_axes((LEFT / WIDTH, bottom_in / h, 0.58 * gw, 0.2 / h))
    ticks = [-0.6, -0.3, 0, 0.3, 0.6]
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels([fs.signed(v, 1) if v else "0" for v in ticks])
    cb.ax.tick_params(labelsize=FONT - 2, length=0)
    cb.outline.set_visible(False)
    cb.set_label("Assortativity of target shares", fontsize=FONT, labelpad=6)
    cb.ax.xaxis.set_label_position("top")
    fig.legend(handles=[Patch(facecolor=NS_FILL, edgecolor="none", label="not significant"),
                        Patch(facecolor="white", edgecolor=HATCH_EC, hatch="///", lw=0.6, label="not testable")],
               loc="lower right", bbox_to_anchor=(1 - RIGHT / WIDTH, (bottom_in - 0.25) / h), frameon=False,
               fontsize=FONT - 2, handlelength=1.2, handleheight=1.0, borderpad=0.1, labelspacing=0.3)


def load(csv_dir: Path, op: str):
    """Read the excess of r over its null mean and q per community and group, communities ordered by size.

    The test compares r with its null, so the excess carries the sign of the result.

    :param csv_dir: [Path] Folder of the stage-4 results.
    :param op: [str] Operation.
    :return: [tuple] Excess and q (community x group), NaN where the cell was not tested.
    """
    t = pd.read_csv(csv_dir / "systematic_behaviour" / "csv" / f"{op}_full_assortativity.csv")
    size = t.groupby("community")["n_accounts"].first().sort_values(ascending=False)
    t["excess"] = t["r_target"] - t["null_mean_target"]
    ex = t.pivot(index="community", columns="group", values="excess").reindex(index=size.index, columns=GROUPS)
    q = t.pivot(index="community", columns="group", values="q_target").reindex(index=size.index, columns=GROUPS)
    return ex, q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", default="results/stage4_analysis", help="Folder of the stage-4 results.")
    ap.add_argument("--out-dir", default="figures/results")
    ap.add_argument("--legend-apart", action="store_true",
                    help="Draw the grids without the legend and the legend alone in target_assortativity_legend.png.")
    args = ap.parse_args()
    fs.PDF = True   # LaTeX takes the vector pdf next to the png
    plt.rcParams.update({"hatch.linewidth": 1.0, "font.size": FONT})
    cmap = plt.get_cmap(fs.DIVERGING)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-VMAX, vmax=VMAX)
    for op in OPERATIONS:
        ex, q = load(Path(args.analysis_dir), op)
        tested, sig = ex.notna().to_numpy(), (q < 0.05).to_numpy()
        n = len(ex)
        bottom = BOTTOM_NO_LEGEND if args.legend_apart else BOTTOM
        h = TOP + CELL_H * n + bottom
        fig = plt.figure(figsize=(WIDTH, h))
        ax = fig.add_axes((LEFT / WIDTH, bottom / h, 1 - (LEFT + RIGHT) / WIDTH, CELL_H * n / h))
        rgba = np.tile(to_rgba("white"), (n, len(GROUPS), 1))
        rgba[tested] = to_rgba(NS_FILL)
        rgba[sig] = cmap(norm(ex.to_numpy()))[sig]
        ax.imshow(rgba, aspect="auto", interpolation="nearest")
        for i, j in zip(*np.where(~tested)):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=HATCH_EC, hatch="///",
                                   lw=0.0, zorder=2))
        for i, j in zip(*np.where(sig)):
            v = ex.iat[i, j]
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.0, ec="#333333", zorder=3))
            ax.text(j, i, fs.signed(v, 2), ha="center", va="center", fontsize=FONT - 2,
                    color="white" if abs(v) > 0.6 * VMAX else "black", zorder=4)
        ax.set_xticks(np.arange(len(GROUPS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(len(GROUPS)), [fs.GROUP_SHORT[g] for g in GROUPS], rotation=45, ha="right",
                      rotation_mode="anchor", fontsize=FONT)
        ax.set_yticks(range(n), [f"c{int(k)}" for k in ex.index], fontsize=FONT)
        for sp in ax.spines.values():
            sp.set_visible(False)

        if not args.legend_apart:
            draw_legend(fig, h, cmap, norm)
        note = (f"{op}: Newman's numeric assortativity, on the coordination network of each community, of the share of "
                "an account's posts naming each group, weighted by p(hate) because naming is not attacking; drawn as its "
                "excess over the mean of the permutation null, r - E0[r], because on a finite graph the null is not "
                "centred on zero. Same scale (+-0.6) for every operation. Framed and numbered: q < 0.05 "
                "(Benjamini-Hochberg across the cells of the operation); grey: not significant; hatched: not testable, "
                "fewer than five of the community's accounts name the group.")
        fs.save(fig, Path(args.out_dir) / f"{op}_target_assortativity.png", note=note)
    if args.legend_apart:
        h = 1.6
        fig = plt.figure(figsize=(WIDTH, h))
        draw_legend(fig, h, cmap, norm, bottom_in=0.55)
        fs.save(fig, Path(args.out_dir) / "target_assortativity_legend.png",
                note="Colour scale and states shared by the four target-assortativity figures.")


if __name__ == "__main__":
    main()

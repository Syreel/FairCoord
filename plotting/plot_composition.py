"""Draw per operation the share of each community's and the control's identity posts that name each group.
Usage: python plotting/plot_composition.py [--out-dir DIR]   (<op>_full_composition.png)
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
from matplotlib.colors import Normalize  # noqa: E402
from config import OPERATIONS  # noqa: E402
from target_model import REPORTABLE as GROUPS  # noqa: E402

# Canvas half of BIG_WIDTH (13.8 in), as the assortativity figures; type 22 pt. Margins in inches and the row
# height are the same in every figure, so the cells match across operations.
WIDTH, FONT = 6.9, 22
LEFT, RIGHT, TOP = 1.35, 0.1, 0.1
BOTTOM = 1.55       # room for the group labels
CELL_H = 0.76
LEGEND_LABEL = "Percentage of identity posts (%)"


def legend_figure(out_dir: Path, cmap, norm) -> None:
    """Draw the shared 0-100 colour bar alone (composition_legend.png), at the width of the grids above it.

    :param out_dir: [Path] Output folder.
    :param cmap: [Colormap] Colour map of the grids.
    :param norm: [Normalize] Scale of the grids.
    """
    h = 1.5
    fig = plt.figure(figsize=(WIDTH, h))
    gw = 1 - (LEFT + RIGHT) / WIDTH
    cax = fig.add_axes((LEFT / WIDTH, 0.45 / h, 0.75 * gw, 0.2 / h))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=[0, 25, 50, 75, 100])
    cb.ax.set_xticklabels([f"{t}%" for t in [0, 25, 50, 75, 100]])
    cb.ax.tick_params(labelsize=FONT - 2, length=0)
    cb.outline.set_visible(False)
    cb.set_label(LEGEND_LABEL, fontsize=FONT, labelpad=6)
    cb.ax.xaxis.set_label_position("top")
    fs.save(fig, out_dir / "composition_legend.png",
            note="Colour scale shared by the four composition figures: share of a unit's identity posts naming the group.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", default="results/stage4_analysis/fairness/csv")
    ap.add_argument("--out-dir", default="figures/results")
    args = ap.parse_args()
    fs.PDF = True   # LaTeX takes the vector pdf next to the png
    plt.rcParams.update({"font.size": FONT})
    cmap = plt.get_cmap(fs.SEQ_SHARE)
    norm = Normalize(0, 100)
    for op in OPERATIONS:
        comp = pd.read_csv(Path(args.csv_dir) / f"{op}_full_composition.csv", index_col=0).reindex(columns=GROUPS)
        n = len(comp)
        h = TOP + CELL_H * n + BOTTOM
        fig = plt.figure(figsize=(WIDTH, h))
        ax = fig.add_axes((LEFT / WIDTH, BOTTOM / h, 1 - (LEFT + RIGHT) / WIDTH, CELL_H * n / h))
        v = comp.to_numpy(dtype=float)
        ax.imshow(cmap(norm(np.nan_to_num(v))), aspect="auto", interpolation="nearest")
        for i, j in np.ndindex(v.shape):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.0f}%", ha="center", va="center", fontsize=FONT - 2,
                        color="white" if v[i, j] > 55 else "black")
        if "control" in comp.index:
            ax.axhline(list(comp.index).index("control") - 0.5, color="black", lw=1.4)
        ax.set_xticks(np.arange(len(GROUPS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(len(GROUPS)), [fs.GROUP_SHORT[g] for g in GROUPS], rotation=45, ha="right",
                      rotation_mode="anchor", fontsize=FONT)
        ax.set_yticks(range(n), ["Control" if c == "control" else c for c in comp.index], fontsize=FONT)
        for sp in ax.spines.values():
            sp.set_visible(False)
        note = (f"{op}: per community (coordinated accounts) and the control, the share of its posts naming a protected "
                "group that name each group; rows sum to 100, and a post naming two groups counts in both columns. "
                "Groups are comparable within a row, because the comparison is within the unit. Communities with at "
                "least ten accounts naming a group, ordered by mentions; same scale for every operation.")
        fs.save(fig, Path(args.out_dir) / f"{op}_full_composition.png", note=note)
    legend_figure(Path(args.out_dir), cmap, norm)


if __name__ == "__main__":
    main()

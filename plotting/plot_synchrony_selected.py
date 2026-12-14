"""Draw the daily synchrony of selected communities for the text and of every community for the appendix.
Usage: python plotting/plot_synchrony_selected.py   (figures/results/synchrony_selected_full, figures/appendix/<op>_full_synchrony_<n>)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_analysis/method/serial_behaviour"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_coordination/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2_targets/method"))
import figure_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from common import drop_low_coverage, explode_groups, load  # noqa: E402
from target_spikes import synchrony_panel, windows  # noqa: E402
from config import OPERATIONS  # noqa: E402
from target_model import REPORTABLE  # noqa: E402

# iran1 c153 is left out: its case (two accounts, 825 attacks in one day) cannot show on an axis of
# accounts, so it stays in the text only.
PANELS = [("uae", 55), ("venezuela1", 20), ("venezuela1", 150), ("venezuela1", 14)]
# x axis starts here instead of at the first attack: c55 has 5 attacks before 2018 (one in 2013,
# four in 2016) against 367 in 2018-2019, and the full span leaves the panel empty.
X_START = {("uae", 55): "2018-01-01"}
# Type at 18 pt on a 13.8 in canvas (fs.BIG_WIDTH): scaled to the text width it prints at about 8.5 pt, as the
# other figures. Daily lines are widened by the same factor as the canvas.
WIDTH, FONT = 13.8, 18
APPENDIX_FONT, PER_FIGURE = 20, 5   # appendix figures: labels at 20 pt, at most five communities each
NOTE = ("One line per day: the share of the accounts that ever attack that group who attacked it on that day. "
        "The denominator is those accounts and not the whole community, because most members never touch a given "
        "target. Groups are drawn a few hours apart so two peaks on the same day stay visible. The null (shifting "
        "each account's own timeline by a random offset) is in the text.")


def panel(ax, op, comm, data, colour, k, x_start=None, font=FONT):
    """Draw one community's panel with target_spikes.synchrony_panel, without the dashed null lines.

    :param ax: [Axes] Panel.
    :param op: [str] Operation.
    :param comm: [int] Community.
    :param data: [dict] Spikes, posts and attacks of each operation.
    :param colour: [dict] Colour of each group.
    :param k: [float] Scale of the line widths.
    :param x_start: [str | None] First day of the x axis, if not the first attack.
    :param font: [float] Type size in points.
    """
    s, d, hits = data[op]
    synchrony_panel(ax, s, d, hits, comm, colour, prefix=f"{op} · ")
    ax.set_ylabel("")
    for ln in list(ax.lines):           # the dashed null lines: not drawn
        if ln.get_linestyle() == "--":
            ln.remove()
    for c in ax.collections:            # the daily lines, widened with the canvas
        c.set_linewidth(1.2 * k)
    for loc in ("left", "center", "right"):     # titles are left-aligned in figure_style: resize whichever is set
        if ax.get_title(loc=loc):
            ax.set_title(ax.get_title(loc=loc), loc=loc, fontsize=font)
    ax.tick_params(labelsize=font)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 50, 100])
    attacks = hits[(hits["community"] == comm)]["w"].dt.to_timestamp()
    start = pd.Timestamp(x_start) if x_start else attacks.min()
    shown = attacks[attacks >= start]
    if len(shown) < len(attacks):
        print(f"  {op} c{comm}: {len(attacks) - len(shown)} attacks before {start.date()} not shown")
    days = (shown.max() - shown.min()).days
    pad = pd.Timedelta(days=max(1, int(days * 0.02)))
    ax.set_xlim(shown.min() - pad, shown.max() + pad + pd.Timedelta(days=1))
    if days < 20:
        # A few days only: one tick per day, plain dates instead of hours.
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1 if font <= 18 else 2))   # day labels touch above 18 pt
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    else:
        # At most about six labels, as "Mar 2017": monthly labels touch at this type size.
        step = max(1, int(np.ceil(days / 30 / 6)))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=step))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def figure(panels, data, colour, groups, out, panel_h, k, x_starts=None, font=FONT):
    """Draw a column of community panels with a shared legend and save it.

    :param panels: [list] (operation, community) of each panel, top to bottom.
    :param data: [dict] Spikes, posts and attacks of each operation.
    :param colour: [dict] Colour of each group.
    :param groups: [list] Groups in the legend.
    :param out: [str | Path] Output file.
    :param panel_h: [float] Height of a panel in inches.
    :param k: [float] Scale of the line widths.
    :param x_starts: [dict | None] First day of the x axis of some panels.
    :param font: [float] Type size in points.
    """
    fig, axes = plt.subplots(len(panels), 1, figsize=(WIDTH, panel_h * len(panels) + 1.2), squeeze=False)
    for ax, (op, comm) in zip(axes[:, 0], panels):
        panel(ax, op, comm, data, colour, k, (x_starts or {}).get((op, comm)), font)
    fig.supylabel("Daily active attackers (%)", fontsize=font, x=0.005)
    axes[-1, 0].set_xlabel("Day", fontsize=font)
    handles = [plt.Line2D([], [], color=colour[g], lw=4, label=fs.GROUP_NAME.get(g, g)) for g in groups]
    fig.tight_layout(rect=(0.03, 0, 1,   # left strip: the shared y label
                      1 - 0.75 / (panel_h * len(panels) + 1.2)))
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               fontsize=font, handlelength=1.4, columnspacing=1.2, frameon=False)
    # No title in the image: it goes in the LaTeX caption. The note is never drawn.
    fs.save(fig, out, note=NOTE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--csv-dir", default="results/stage4_analysis/serial_behaviour/csv")
    ap.add_argument("--out", default="figures/results/synchrony_selected_full.png")
    ap.add_argument("--appendix-dir", default="figures/appendix")
    args = ap.parse_args()
    fs.PDF = True   # LaTeX takes the vector pdf next to the png
    data = {}
    for op in OPERATIONS:
        # Same filtering as target_spikes.main: coverage guard, then daily windows.
        d = windows(drop_low_coverage(load(f"{args.hate_dir}/{op}_full.csv"),
                                      f"datasets/{op}_full_posts.csv", 50.0), "D")
        s = pd.read_csv(Path(args.csv_dir) / f"{op}_full_spikes.csv").dropna(subset=["p_sync"])
        hits = explode_groups(d[(~d["isControl"]) & d["hit"]]).dropna(subset=["community"])
        data[op] = (s, d, hits)
    # Legend lists every reported group, gay people too: listing a group no panel shows says so rather than
    # hiding it.
    groups = sorted({g for s, _, _ in data.values() for g in s["target"]} | set(REPORTABLE))
    colour = fs.group_colours(groups)
    # The selected figure was 16 cm wide at full text width: lines widened by 13.8 in / 16 cm.
    figure(PANELS, data, colour, groups, Path(args.out), 2.9, WIDTH / (16 * 2.54 ** -1), X_START, font=FONT)
    # Appendix: every community of the operation, as target_spikes.plot_synchrony orders them (11 in wide there), at
    # APPENDIX_FONT, in figures of at most PER_FIGURE communities (<op>_full_synchrony_1.png, _2.png, ...).
    for op, (s, _, _) in data.items():
        comms = sorted(s["community"].unique(), key=lambda c: -s.loc[s["community"] == c, "max_accounts_together"].max())
        parts = [comms[i:i + PER_FIGURE] for i in range(0, len(comms), PER_FIGURE)]
        for n, part in enumerate(parts, 1):
            name = f"{op}_full_synchrony_{n}.png" if len(parts) > 1 else f"{op}_full_synchrony.png"
            out = Path(args.appendix_dir) / name
            figure([(op, c) for c in part], data, colour, groups, out, 2.9, WIDTH / 11, font=APPENDIX_FONT)


if __name__ == "__main__":
    main()

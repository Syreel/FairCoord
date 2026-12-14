"""Draw the monthly target mix and active accounts of selected units for the text and of every unit for the appendix.
Usage: python plotting/plot_targets_over_time_selected.py   (figures/results/<op>_targets_over_time_selected.png)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_analysis/method/serial_behaviour"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_coordination/method"))
import figure_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from common import drop_low_coverage, explode_groups, load  # noqa: E402
from temporal_targets import marker_diameter, monthly_shares  # noqa: E402
from config import OPERATIONS  # noqa: E402

# Okabe-Ito, one colour per group, for these figures.
COLOUR = {"Muslims": "#D55E00", "immigrants": "#0072B2", "women": "#009E73", "jews": "#CC79A7",
          "black people": "#E69F00", "gay people": "#56B4E9"}
ACTIVE = "#6C757D"
GRID = "#EAEAEA"
MARGINAL = 5.0   # a group whose share stays under this in every month of every unit shown is drawn faint
MARKER = 0.7     # marker scale against temporal_targets, so the dots do not hide the lines
MIN_HITS = 20    # same as temporal_targets --min-hits: months below it are not drawn
SIZE_MAX = 62    # hateful posts at which the marker stops growing (temporal_targets.marker_diameter)
FONT = 18
SPLIT = {"iran1": [2, 4]}   # appendix figures split into parts of this many units, in order
# Selected figures: per figure the units top to bottom with their x axis; an axis is a list of segments
# (first month, last month, tick step in months), more than one = a broken axis with widths in "widths".
SELECTED = {
    "venezuela1": {"units": [("coordinated", "a"), ("c14", "a"), ("control", "a")],
                   "xaxes": {"a": [("2016-10", "2017-11", 4)]}},
    "uae": {"units": [("coordinated", "a"), ("c323", "a"), ("control", "b")],
            # The control's usable months start in 2013: 2013-2017 (six sparse months) compressed on the left.
            "xaxes": {"a": [("2017-10", "2019-06", 6)], "b": [("2013-07", "2017-09", 24), ("2017-10", "2019-06", 6)]},
            "widths": {"b": (0.33, 0.67)}},
}


def prepare(hate_dir: str, op: str):
    """Read the posts of an operation filtered as temporal_targets.main does: coverage guard, months, attacks.

    :param hate_dir: [str] Folder of the stage-3 files.
    :param op: [str] Operation.
    :return: [tuple] Posts with their month, and one row per hateful post and group.
    """
    d = drop_low_coverage(load(f"{hate_dir}/{op}_full.csv"), f"datasets/{op}_full_posts.csv", 50.0)
    d["month"] = pd.to_datetime(d["created"], errors="coerce", format="mixed").dt.to_period("M")
    d = d.dropna(subset=["month"])
    return d, explode_groups(d[d["hit"]])


def unit_data(d, hits, groups, unit, csv_dir, op):
    """Compute the monthly shares, active accounts and hateful posts of one unit, checked against the saved csv.

    :param d: [pd.DataFrame] Posts of prepare.
    :param hits: [pd.DataFrame] Hateful posts and groups of prepare.
    :param groups: [list] Groups.
    :param unit: [str] coordinated, control or a community as c<number>.
    :param csv_dir: [str] Folder of the monthly csv of temporal_targets.py.
    :param op: [str] Operation.
    :return: [tuple] Monthly shares, active accounts and hateful posts.
    """
    if unit in ("coordinated", "control"):
        sub = hits[hits["isControl"] == (unit == "control")]
        active = d[d["isControl"] == (unit == "control")].groupby("month")["user"].nunique()
    else:
        coord = hits[~hits["isControl"]].dropna(subset=["community"])
        sub = coord[coord["community"].astype(float) == float(unit[1:])]
        active = sub.groupby("month")["user"].nunique()
    sh = monthly_shares(sub, groups, MIN_HITS)
    ref = pd.read_csv(Path(csv_dir) / f"{op}_full_{unit}_monthly.csv", index_col=0)
    assert list(ref.index) == [str(m) for m in sh.index], f"{op} {unit}: months differ from the csv"
    assert float((ref - sh[ref.columns].set_axis(ref.index)).abs().max().max()) < 1e-9, f"{op} {unit}: shares"
    return sh, active, sub.groupby("month").size().reindex(sh.index)


def draw_unit(fig, cell, unit, data, segments, widths, k):
    """Draw a unit as a top panel (share of hateful posts per group) over a bottom one (active accounts).

    :param fig: [Figure] Figure.
    :param cell: [SubplotSpec] Cell of the unit.
    :param unit: [str] Unit.
    :param data: [tuple] Output of unit_data.
    :param segments: [list] (first month, last month, tick step) per segment; more than one is a broken axis.
    :param widths: [list | None] Width ratio of each segment.
    :param k: [float] Scale of the line widths.
    :return: [list] Axes, for the x-axis setup.
    """
    sh, active, cnt = data
    # A group under MARGINAL in every month of this unit is drawn faint, so it does not crowd the main ones.
    major = {g for g in sh.columns if sh[g].max() >= MARGINAL}
    gs = GridSpecFromSubplotSpec(2, len(segments), subplot_spec=cell, height_ratios=[3, 1], hspace=0.08,
                                 width_ratios=widths or [1] * len(segments), wspace=0.05)
    out = []
    top_max = 1
    for j, seg in enumerate(segments):
        lo, hi = pd.Period(seg[0], "M"), pd.Period(seg[1], "M")
        months = pd.period_range(lo, hi, freq="M")
        top = fig.add_subplot(gs[0, j], sharey=out[0][0] if out else None)
        bot = fig.add_subplot(gs[1, j], sharex=top, sharey=out[0][1] if out else None)
        # Full month range: missing months become NaN, so the line breaks instead of bridging.
        v = sh.reindex(months)
        x = v.index.to_timestamp()
        size = marker_diameter(cnt.reindex(months).to_numpy(dtype=float)) * 2 * k * MARKER
        for g in v.columns:
            if not v[g].notna().any():
                continue
            strong = g in major
            top.plot(x, v[g], color=COLOUR[g], lw=(1.6 if strong else 1.0) * k, alpha=1.0 if strong else 0.45,
                     zorder=3 if strong else 2)
            top.scatter(x, v[g], s=(size if strong else size * 0.6) ** 2 / 4, color=COLOUR[g], linewidths=0,
                        alpha=1.0 if strong else 0.45, zorder=4 if strong else 2)
        a = active.reindex(months).fillna(0)
        bot.bar(x, a.to_numpy(), width=25, color=ACTIVE, alpha=0.35, align="center")
        top_max = max(top_max, float(a.max()))
        for ax in (top, bot):
            ax.grid(axis="y", color=GRID, lw=0.6 * k)
            ax.grid(axis="x", visible=False)
            ax.set_xlim(lo.to_timestamp() - pd.Timedelta(days=16), hi.to_timestamp() + pd.Timedelta(days=16))
            ax.tick_params(labelsize=FONT - 2)
        top.tick_params(axis="x", labelbottom=False)
        if j:
            for ax in (top, bot):
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", left=False, labelleft=False)
        out.append((top, bot, seg))
    out[0][0].set_ylim(-4, 104)
    out[0][0].set_yticks([0, 50, 100])
    out[0][1].set_ylim(0, top_max * 1.15)
    out[0][1].yaxis.set_major_locator(plt.MaxNLocator(2, integer=True))
    out[0][0].set_ylabel("% of hateful\nposts", fontsize=FONT - 2)
    out[0][1].set_ylabel("Active\naccounts", fontsize=FONT - 2)
    out[0][0].set_title(unit, fontsize=FONT, loc="left")
    for (t, b, _), (t2, b2, _) in zip(out[:-1], out[1:]):
        # Break marks on the bottom line of the active-accounts panels, where the time axis is interrupted.
        for ax, xpos in ((b, 1), (b2, 0)):
            ax.plot([xpos], [0], transform=ax.transAxes, marker=[(-1, -2), (1, 2)], markersize=8 * k / 2,
                    ls="", markeredgecolor=fs.MUTED, mew=0.8 * k / 2, clip_on=False)
    for _, b, (lo, hi, step) in out:
        if step >= 12:
            b.xaxis.set_major_locator(mdates.YearLocator(step // 12))
            b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        else:
            b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, step)))
            b.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return out


def legend(fig, groups, k, ncol, y):
    """Draw the legend of the groups, the two marker sizes and the grey bars, centred above the figure.

    :param fig: [Figure] Figure.
    :param groups: [list] Groups.
    :param k: [float] Scale of the line widths.
    :param ncol: [int] Columns of the legend.
    :param y: [float] Height of the legend in figure coordinates.
    """
    h = [plt.Line2D([], [], color=COLOUR[g], lw=1.6 * k * 1.5, label=fs.GROUP_NAME[g]) for g in groups]
    for n, txt in ((MIN_HITS, f"{MIN_HITS} hateful posts in the month"), (SIZE_MAX, f"{SIZE_MAX} or more")):
        h.append(plt.Line2D([], [], ls="", marker="o", color=fs.MUTED, markersize=float(marker_diameter(n)) * k * MARKER,
                            label=txt))
    h.append(plt.Rectangle((0, 0), 1, 1, color=ACTIVE, alpha=0.35, label="active accounts"))
    fig.legend(handles=h, ncol=ncol, fontsize=FONT - 2, loc="lower center", bbox_to_anchor=(0.5, y),
               handlelength=1.4, columnspacing=1.0, handletextpad=0.5, frameon=False)


def figure(op, units, axes_of, widths, d, hits, groups, csv_dir, width, k, ncol, out, note, unit_h):
    """Draw the units of an operation top to bottom and save the figure.

    :param op: [str] Operation.
    :param units: [list] Units, top to bottom.
    :param axes_of: [dict] Segments of the x axis of each unit.
    :param widths: [dict] Width ratios of the segments of each unit.
    :param d: [pd.DataFrame] Posts of prepare.
    :param hits: [pd.DataFrame] Hateful posts and groups of prepare.
    :param groups: [list] Groups.
    :param csv_dir: [str] Folder of the monthly csv of temporal_targets.py.
    :param width: [float] Width of the canvas in inches.
    :param k: [float] Scale of the line widths.
    :param ncol: [int] Columns of the legend.
    :param out: [str | Path] Output file.
    :param note: [str] Caption text.
    :param unit_h: [float] Height of a unit in inches.
    """
    data = {u: unit_data(d, hits, groups, u, csv_dir, op) for u in units}
    fig = plt.figure(figsize=(width, unit_h * len(units) + 0.6))
    gs = GridSpec(len(units), 1, figure=fig, hspace=0.38)
    for r, u in enumerate(units):
        draw_unit(fig, gs[r, 0], u, data[u], axes_of[u], widths.get(u), k)
    fig.align_ylabels()
    legend(fig, groups, k, ncol, 0.905 if len(units) <= 3 else 0.93)
    fs.save(fig, out, note=note)
    print(f"  {op}: units {', '.join(units)}; faint per unit: "
          + "; ".join(f"{u} " + (",".join(g for g in data[u][0].columns if data[u][0][g].max() < MARGINAL) or "-")
                      for u in units))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--csv-dir", default="results/stage4_analysis/serial_behaviour/csv")
    args = ap.parse_args()
    fs.PDF = True   # LaTeX takes the vector pdf next to the png
    plt.rcParams.update({"font.size": FONT, "axes.spines.top": False, "axes.spines.right": False})
    note = ("Per unit, top: the share of its hateful posts that name each group, month by month; an allocation and "
            "not a rate, so it sums to 100 each month and a group can rise only if another falls. The line breaks over "
            f"months with fewer than {MIN_HITS} hateful posts; marker size follows the month's count of hateful posts; "
            f"groups that stay under {MARGINAL:.0f}% in every month of a unit are drawn faint in it. Bottom: accounts active that month.")
    for op in OPERATIONS:
        d, hits = prepare(args.hate_dir, op)
        groups = [g for g in COLOUR if g in set(hits["g"])]
        if op in SELECTED:
            spec = SELECTED[op]
            units = [u for u, _ in spec["units"]]
            axes_of = {u: spec["xaxes"][key] for u, key in spec["units"]}
            out = Path("figures/results") / f"{op}_targets_over_time_selected.png"
            # Half the text width: canvas 6.9 in with 18 pt type, scale 6.9 / 2.74 against the old 8 pt figure.
            figure(op, units, axes_of, {u: spec.get("widths", {}).get(key) for u, key in spec["units"]},
                   d, hits, groups, args.csv_dir, 6.9, 6.9 / 2.74, 3, out, note, unit_h=4.3)
        # Appendix: every unit with a monthly csv, coordinated first, communities by months, control last.
        comms = sorted((p.name.split("_")[2] for p in Path(args.csv_dir).glob(f"{op}_full_c*_monthly.csv")
                        if p.name.split("_")[2][1:].isdigit()),
                       key=lambda c: -len(pd.read_csv(Path(args.csv_dir) / f"{op}_full_{c}_monthly.csv")))
        units = [u for u in ["coordinated", *comms, "control"]
                 if (Path(args.csv_dir) / f"{op}_full_{u}_monthly.csv").exists()]
        # From the first to the last month any unit can read, not the whole corpus (uae's posts start in 2011).
        used = pd.concat([pd.read_csv(Path(args.csv_dir) / f"{op}_full_{u}_monthly.csv", index_col=0)
                          for u in units]).index.map(lambda m: pd.Period(m, "M"))
        months = pd.period_range(used.min() - 1, used.max() + 1, freq="M")
        span = len(months) / 12
        step = 24 if span > 6 else 12 if span > 3 else 6
        axes_of = {u: [(str(months[0]), str(months[-1]), step)] for u in units}
        # Split into figures of SPLIT[op] units each, in order (<op>_full_targets_over_time_1.png, _2.png); one figure
        # otherwise. Same axis and unit height in every part, so the parts read at one scale.
        sizes = SPLIT.get(op, [len(units)])
        start = 0
        for n, size in enumerate(sizes, 1):
            part = units[start:start + size]
            start += size
            name = f"{op}_full_targets_over_time_{n}.png" if len(sizes) > 1 else f"{op}_full_targets_over_time.png"
            out = Path("figures/appendix") / name
            figure(op, part, axes_of, {}, d, hits, groups, args.csv_dir, 13.8, 13.8 / 11, 5, out, note, unit_h=3.9)


if __name__ == "__main__":
    main()

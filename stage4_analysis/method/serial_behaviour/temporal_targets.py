"""Track the monthly target mix of each side and community, and test whether it changes more than chance.
Usage:
    python stage4_analysis/method/serial_behaviour/temporal_targets.py --input results/stage3_hate/uae_full.csv --out-prefix results/stage4_analysis/uae_full
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "plotting"))
# Imported first: it selects the non-interactive backend and installs the shared rcParams.
import figure_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from common import drop_low_coverage, explode_groups, load  # noqa: E402

def monthly_shares(hits: pd.DataFrame, groups: list[str], min_hits: int) -> pd.DataFrame:
    """Compute the share of each group per month, over the months with enough hateful posts.

    :param hits: [pd.DataFrame] Attacks with their month, one row per post and group.
    :param groups: [list] Groups.
    :param min_hits: [int] Hateful posts a month needs.
    :return: [pd.DataFrame] Shares (%), months x groups.
    """
    t = hits.pivot_table(index="month", columns="g", values="id", aggfunc="count", fill_value=0)
    t = t.reindex(columns=groups, fill_value=0)
    t = t[t.sum(axis=1) >= min_hits]
    return t.div(t.sum(axis=1), axis=0) * 100 if len(t) else t


def churn(shares: pd.DataFrame, counts: pd.Series, n_null: int,
          rng: np.random.Generator) -> dict:
    """Measure how unstable the target mix is against chance: dominant target and its switches, and the total-variation
    distance between consecutive months. The null redraws each month from the pooled distribution with that month's
    own count.

    :param shares: [pd.DataFrame] Output of monthly_shares.
    :param counts: [pd.Series] Hateful posts per month.
    :param n_null: [int] Null draws.
    :param rng: [np.random.Generator] Random generator.
    :return: [dict] Observed and null statistics with their p.
    """
    if len(shares) < 2:
        return {}
    dom = shares.idxmax(axis=1)
    tv = (shares.diff().abs().sum(axis=1) / 2).dropna()
    half = len(shares) // 2
    first, second = shares.iloc[:half].mean(), shares.iloc[half:].mean()
    obs_tv, obs_sw = float(tv.median()), int((dom != dom.shift()).sum() - 1)

    pooled = shares.mul(counts.reindex(shares.index), axis=0).sum()
    pooled = (pooled / pooled.sum()).to_numpy()
    n = counts.reindex(shares.index).to_numpy()
    null_tv, null_sw = np.empty(n_null), np.empty(n_null)
    for i in range(n_null):
        draw = np.vstack([rng.multinomial(int(k), pooled) for k in n]).astype(float)
        sh = draw / np.clip(draw.sum(axis=1, keepdims=True), 1, None) * 100
        d = np.abs(np.diff(sh, axis=0)).sum(axis=1) / 2
        null_tv[i] = np.median(d)
        dm = sh.argmax(axis=1)
        null_sw[i] = int((np.diff(dm) != 0).sum())
    return {"months": len(shares), "median_hits": float(np.median(n)),
            "dominant_first": dom.iloc[0], "dominant_last": dom.iloc[-1],
            "n_switches": obs_sw, "null_switches": float(null_sw.mean()),
            # Both p-values count null draws at least as unstable as the observed.
            "p_switches": float((null_sw >= obs_sw).mean()),
            "tv_median_pp": obs_tv, "null_tv_pp": float(null_tv.mean()),
            "p_tv": float((null_tv >= obs_tv).mean()),
            "tv_halves_pp": float(np.abs(first - second).sum() / 2)}


MIX_NOTE = ("One panel per unit, on a shared time axis; the line breaks over months with "
            "too few hateful posts to read instead of crossing them. This is an allocation "
            "and not a rate: it answers what share of THAT unit's hateful posts named each "
            "group, so it sums to 100 inside a panel and a group can only rise if another "
            "falls. How much hate a unit produces at all is the bands figure. Marker size "
            "follows the month's count of hateful posts, the dotted line is the group's "
            "share over the whole coordinated side, and the grey area on the right axis is "
            "how many accounts were active that month.")


def marker_diameter(n_hateful) -> np.ndarray:
    """Size the marker of a month by its count of hateful posts (it saturates at about 62).

    :param n_hateful: [array-like] Hateful posts per month.
    :return: [np.ndarray] Marker diameter in points.
    """
    return np.clip(np.sqrt(np.asarray(n_hateful, dtype=float)) * 1.4, 2.0, 11.0) / 2


def mix_panel(ax, v: pd.DataFrame, a: pd.Series | None, cnt: pd.Series | None,
              baseline: pd.Series, months: pd.PeriodIndex, colour: dict, lw: float = 1.5):
    """Draw one unit's monthly target mix, with its active accounts as a grey area on a right axis. Active accounts
    are a confound check: a shift produced by one account going quiet is not a shift in the campaign.

    :param ax: [Axes] Panel.
    :param v: [pd.DataFrame] Monthly shares.
    :param a: [pd.Series | None] Active accounts per month.
    :param cnt: [pd.Series | None] Hateful posts per month, for the marker size.
    :param baseline: [pd.Series] Share of each group over the whole coordinated side.
    :param months: [pd.PeriodIndex] Months of the axis.
    :param colour: [dict] Colour of each group.
    :param lw: [float] Line width.
    :return: [Axes | None] The right axis, so the caller can label it.
    """
    # Full month range: missing months become NaN, so the line breaks instead of bridging.
    v = v.reindex(months)
    x = v.index.to_timestamp()
    ax2 = None
    if a is not None:
        ax2 = ax.twinx()
        ax2.fill_between(x, a.reindex(months).to_numpy(), color=fs.FAINT, alpha=0.45, zorder=0)
        ax2.set_ylabel("active\naccounts", fontsize=fs.TINY, color=fs.MUTED)
        ax2.tick_params(labelsize=fs.TINY - 0.5, colors=fs.MUTED)
        ax2.spines["right"].set_visible(True)
    for g in v.columns:
        if not v[g].notna().any():
            continue
        if g in baseline.index:
            ax.axhline(baseline[g], color=colour[g], lw=0.9, ls=":", alpha=0.55, zorder=1)
        ax.plot(x, v[g], lw=lw, color=colour[g], label=g, zorder=3)
        if cnt is not None:
            size = marker_diameter(cnt.reindex(months).to_numpy(dtype=float)) * 2
            ax.scatter(x, v[g], s=size ** 2 / 4, color=colour[g], zorder=4, linewidths=0)
    ax.grid()
    ax.set_zorder(2)
    ax.patch.set_visible(False)
    return ax2


def plot_panels(series: dict, active: dict, counts: dict, baseline: pd.Series,
                months: pd.PeriodIndex, title: str, ylabel: str, path: str) -> None:
    """Draw one panel per unit on a shared month axis; the dashed line is the operation's overall share.

    Allocation, not a rate: of the unit's hateful posts that month, the share naming each group
    (sums to 100). Marker size follows the month's hateful post count.

    :param series: [dict] Monthly shares of each unit.
    :param active: [dict] Active accounts per month of each unit.
    :param counts: [dict] Hateful posts per month of each unit.
    :param baseline: [pd.Series] Share of each group over the whole coordinated side.
    :param months: [pd.PeriodIndex] Months of the axis.
    :param title: [str] Figure title.
    :param ylabel: [str] Y-axis label.
    :param path: [str] Output file.
    """
    series = {k: v for k, v in series.items() if not v.empty}
    if not series:
        return
    n = len(series)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.1 * n + 1.2), squeeze=False, sharex=True)
    groups = sorted({g for v in series.values() for g in v.columns})
    colour = fs.group_colours(groups)
    for ax, (label, v) in zip(axes[:, 0], series.items()):
        cnt = counts.get(label)
        mix_panel(ax, v, active.get(label), cnt, baseline, months, colour)
        rng_txt = ""
        if cnt is not None and len(cnt):
            rng_txt = f"\nn = {int(cnt.min())}-{int(cnt.max())} hateful posts/month"
        ax.set_ylabel(f"{label}\n{ylabel}{rng_txt}", fontsize=fs.TINY)
    handles = [plt.Line2D([], [], color=colour[g], lw=2, label=g) for g in groups]
    handles.append(plt.Line2D([], [], color=fs.MUTED, lw=0.9, ls=":",
                              label="the coordinated side's overall share"))
    axes[0, 0].legend(handles=handles, ncol=min(len(groups) + 1, 4),
                      loc="lower left", bbox_to_anchor=(0, 1.02))
    axes[-1, 0].set_xlabel("Month")
    fig.tight_layout()
    fs.save(fig, path, title=title,
            note=MIX_NOTE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output of the corpus.")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--min-hits", type=int, default=20,
                    help="Hateful posts a month needs before its target mix is read.")
    ap.add_argument("--min-months", type=int, default=6,
                    help="Months a community needs before its churn is reported.")
    ap.add_argument("--n-null", type=int, default=2000,
                    help="Multinomial redraws for the sampling-noise null.")
    ap.add_argument("--timeline", default=None,
                    help="Corpus CSV with every post. Defaults to datasets/<corpus>_posts.csv. "
                         "Used only to measure how much of each community the pipeline reads.")
    ap.add_argument("--min-coverage", type=float, default=50.0,
                    help="Drop coordinated communities read below this share of their posts.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    base = Path(args.out_prefix)
    # Outputs go to serial_behaviour/; --out-prefix names only the corpus.
    csv_dir = base.parent / "serial_behaviour" / "csv"
    plot_dir = base.parent / "serial_behaviour" / "plots"
    for _d in (csv_dir, plot_dir, base.parent / "log"):
        _d.mkdir(parents=True, exist_ok=True)
    csv_p, plot_p = str(csv_dir / base.name), str(plot_dir / base.name)
    d = load(args.input)
    d = drop_low_coverage(d, args.timeline or f"datasets/{Path(args.input).stem}_posts.csv",
                          args.min_coverage)
    d["month"] = pd.to_datetime(d["created"], errors="coerce", format="mixed").dt.to_period("M")
    d = d.dropna(subset=["month"])
    hits = explode_groups(d[d["hit"]])
    groups = sorted(hits["g"].unique())
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    print(f"=== {args.input} | monthly target mix ===")
    print(f"    {len(hits):,} hateful (post, group) pairs over "
          f"{d['month'].nunique()} months, {len(groups)} groups\n")

    rows = []
    # Collected here and drawn once at the end: one figure per corpus, one panel per unit.
    mix_series, mix_active, mix_counts = {}, {}, {}
    for side, sub in (("coordinated", hits[~hits["isControl"]]), ("control", hits[hits["isControl"]])):
        sh = monthly_shares(sub, groups, args.min_hits)
        if sh.empty:
            print(f"--- {side}: no month reaches {args.min_hits} hateful posts\n")
            continue
        active = d[d["isControl"] == (side == "control")].groupby("month")["user"].nunique()
        c = churn(sh, sub.groupby("month").size(), args.n_null, rng)
        print(f"--- {side}: {c.get('months', 0)} usable months, median "
              f"{c.get('median_hits', 0):.0f} hits/month")
        print(f"      dominant {c.get('dominant_first')} -> {c.get('dominant_last')} | "
              f"switches {c.get('n_switches')} (chance {c.get('null_switches', 0):.1f}, "
              f"p={c.get('p_switches', 1):.3f})")
        print(f"      month-to-month distance {c.get('tv_median_pp', 0):.1f} pp "
              f"(chance {c.get('null_tv_pp', 0):.1f}, p={c.get('p_tv', 1):.3f}) | "
              f"halves {c.get('tv_halves_pp', 0):.1f} pp")
        sh.to_csv(f"{csv_p}_{side}_monthly.csv")
        mix_series[side], mix_active[side] = sh, active
        mix_counts[side] = sub.groupby("month").size().reindex(sh.index)
        rows.append({"unit": side, **c})

    coord = hits[~hits["isControl"]].dropna(subset=["community"])
    for comm, sub in coord.groupby("community"):
        sh = monthly_shares(sub, groups, args.min_hits)
        if len(sh) < args.min_months:
            continue
        c = churn(sh, sub.groupby("month").size(), args.n_null, rng)
        label = f"c{int(float(comm))}"
        rows.append({"unit": label, **c})
        sh.to_csv(f"{csv_p}_{label}_monthly.csv")
        # Communities go before the control, biggest first.
        mix_series[label] = sh
        mix_active[label] = sub.groupby("month")["user"].nunique()
        mix_counts[label] = sub.groupby("month").size().reindex(sh.index)

    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(f"{csv_p}_churn.csv", index=False)
        print(f"\n--- per community (>= {args.min_months} usable months)")
        print(out.round(3).to_string(index=False))
        print(f"\nSaved {csv_p}_churn.csv")

    name = Path(args.input).stem
    # Flat reference: each group's share over the whole coordinated side.
    co_hits = hits[~hits["isControl"]]
    baseline = (co_hits["g"].value_counts(normalize=True) * 100) if len(co_hits) else pd.Series(dtype=float)
    months = pd.period_range(d["month"].min(), d["month"].max(), freq="M")
    order = (["coordinated"]
             + sorted((k for k in mix_series if k.startswith("c") and k != "control"),
                      key=lambda k: -mix_series[k].shape[0])
             + ["control"])
    ordered = {k: mix_series[k] for k in order if k in mix_series}
    plot_panels(ordered, mix_active, mix_counts, baseline, months,
                f"{fs.corpus_label(name)} — which groups each unit's hate is aimed at, month by month "
                f"(share of that unit's hateful posts; sums to 100 each month)",
                "% of its hateful\nposts that month", f"{plot_p}_targets_over_time.png")


if __name__ == "__main__":
    main()

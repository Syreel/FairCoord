"""Test whether a community's attacks on a group bunch into few days beyond its activity, and whether they are synchronous.
Usage:
    python stage4_analysis/method/serial_behaviour/target_spikes.py --input results/stage3_hate/uae_full.csv \
        --out-prefix results/stage4_analysis/uae_full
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
from common import benjamini_hochberg, drop_low_coverage, explode_groups, load, test_rng  # noqa: E402


def windows(d: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Add the time window of each post, dropping the posts without a date.

    :param d: [pd.DataFrame] Posts with created.
    :param freq: [str] Window, D for day or W for week.
    :return: [pd.DataFrame] Posts with their window in column w.
    """
    # pandas silently ignores a multiplier in `to_period` ("3D" gives daily periods).
    if freq[:1].isdigit():
        raise SystemExit(f"--freq {freq}: pandas drops the multiplier in to_period, use D or W")
    ts = pd.to_datetime(d["created"], errors="coerce", format="mixed")
    return d.loc[ts.notna()].assign(w=ts[ts.notna()].dt.to_period(freq))


def _synchrony(gh: pd.DataFrame, index: pd.Index, n_null: int,
               rng: np.random.Generator) -> tuple[int, float, float]:
    """Test whether the accounts attack together, or each one is merely bursty on its own.

    Statistic: the largest number of distinct accounts attacking in one window. Null: each
    account's timeline shifted circularly by its own offset, keeping its count and rhythm.

    :param gh: [pd.DataFrame] Attacks of the cell with their window.
    :param index: [pd.Index] Windows of the calendar.
    :param n_null: [int] Shifted timelines.
    :param rng: [np.random.Generator] Generator of this test.
    :return: [tuple] Observed maximum, null mean and p.
    """
    pos = {w: i for i, w in enumerate(index)}
    n_w = len(index)
    # One entry per (account, window): the statistic counts distinct accounts, in the null too.
    rows = [np.unique([pos[w] for w in g["w"] if w in pos])
            for _, g in gh.groupby("user")]
    rows = [r for r in rows if len(r)]
    if len(rows) < 2 or n_w < 3:
        return 0, np.nan, np.nan
    mat = np.zeros((len(rows), n_w), dtype=bool)
    for i, r in enumerate(rows):
        mat[i, r] = True
    obs = int(mat.sum(axis=0).max())
    null = np.empty(n_null)
    for j in range(n_null):
        shifts = rng.integers(0, n_w, size=len(rows))
        null[j] = max(np.bincount(np.concatenate(
            [(r + s) % n_w for r, s in zip(rows, shifts)]), minlength=n_w))
    return obs, float(null.mean()), float((null >= obs).mean())


def spikes(d: pd.DataFrame, min_accounts: int, min_hits: int, n_null: int, seed: int) -> pd.DataFrame:
    """Test, per community and group, how concentrated the attacks are in time and how synchronous its accounts are.

    The null spreads the same attacks over the same windows in proportion to the community's
    activity. `peak_share` catches one big day, `hhi` a few days that carry everything. The target
    comes from stage 2, which CoordGalaxy's time windows never saw, so the test is not circular.

    :param d: [pd.DataFrame] Posts of common.load with their window.
    :param min_accounts: [int] Accounts a community needs.
    :param min_hits: [int] Attacks a cell needs.
    :param n_null: [int] Null draws.
    :param seed: [int] Base seed; each test derives its own generator.
    :return: [pd.DataFrame] Statistics, nulls, p and q of each cell.
    """
    rng_peak, rng_sync = test_rng(seed, "peak_concentration"), test_rng(seed, "synchrony")
    co = d[~d["isControl"]].dropna(subset=["community"])
    size = co.groupby("community")["user"].nunique()
    keep = size[size >= min_accounts].index
    co = co[co["community"].isin(keep)]
    hits = explode_groups(co[co["hit"]])
    rows = []
    for comm, act in co.groupby("community"):
        # Baseline activity: every post the community made, not only hateful ones.
        base = act.groupby("w").size()
        base = base[base > 0]
        if len(base) < 3:
            continue
        p = (base / base.sum()).to_numpy()
        sub = hits[hits["community"] == comm]
        for g, gh in sub.groupby("g"):
            k = gh.groupby("w").size().reindex(base.index, fill_value=0).to_numpy()
            K = int(k.sum())
            if K < min_hits:
                continue
            obs_peak, obs_hhi = k.max() / K, float(((k / K) ** 2).sum())
            draw = rng_peak.multinomial(K, p, size=n_null).astype(float)
            null_peak = draw.max(axis=1) / K
            null_hhi = ((draw / K) ** 2).sum(axis=1)
            peak_w = base.index[int(np.argmax(k))]
            in_peak = gh[gh["w"] == peak_w]
            obs_acc, null_acc, p_sync = _synchrony(gh, base.index, n_null, rng_sync)
            rows.append({
                "community": comm, "target": g, "n_attacks": K,
                "n_windows": int((k > 0).sum()), "peak_window": str(peak_w),
                "peak_share": obs_peak, "null_peak_share": float(null_peak.mean()),
                "p_peak": float((null_peak >= obs_peak).mean()),
                "hhi": obs_hhi, "null_hhi": float(null_hhi.mean()),
                "p_hhi": float((null_hhi >= obs_hhi).mean()),
                "attacks_in_peak": len(in_peak),
                "accounts_in_peak": int(in_peak["user"].nunique()),
                "max_accounts_together": obs_acc,
                "null_accounts_together": null_acc, "p_sync": p_sync,
                "community_accounts": int(size[comm])})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_peak"] = benjamini_hochberg(out["p_peak"].to_numpy())
    out["q_hhi"] = benjamini_hochberg(out["p_hhi"].to_numpy())
    ok = out["p_sync"].notna()
    out.loc[ok, "q_sync"] = benjamini_hochberg(out.loc[ok, "p_sync"].to_numpy())
    return out.sort_values("p_sync")




SYNC_NOTE = ("One line per day: the share of the accounts that ever attack that group who "
             "attacked it on that day. The denominator is those accounts and not the whole "
             "community, because most members never touch a given target and dividing by "
             "the community buries the result. The dashed line is what the null gives, "
             "which shifts each account's own timeline by its own random offset: it keeps "
             "each account's number of attacks and its rhythm, and destroys only the "
             "alignment between accounts. Groups are drawn a few hours apart so two peaks "
             "on the same day stay visible.")


def synchrony_panel(ax, s: pd.DataFrame, d: pd.DataFrame, hits: pd.DataFrame, comm,
                    colour: dict, prefix: str = "") -> None:
    """Draw one community's panel of the synchrony figure.

    :param ax: [Axes] Panel.
    :param s: [pd.DataFrame] Rows of the spikes table.
    :param d: [pd.DataFrame] Posts with their window.
    :param hits: [pd.DataFrame] Attacks, one row per post and group.
    :param comm: [float] Community.
    :param colour: [dict] Colour of each group.
    :param prefix: [str] Text before the panel title.
    """
    rows = s[s["community"] == comm]
    n_acc = int(rows["community_accounts"].iloc[0])
    sub = hits[hits["community"] == comm]
    posts = d[(~d["isControl"]) & (d["community"] == comm)]
    mean_posts = len(posts) / max(posts["user"].nunique(), 1)
    for j, r in enumerate(rows.sort_values("target").itertuples()):
        g = sub[sub["g"] == r.target]
        # Denominator: the accounts that ever attack this group, not the whole community.
        ever = max(g["user"].nunique(), 1)
        per_day = g.groupby("w")["user"].nunique() / ever * 100
        # Small offset per group, so two groups peaking on the same day stay visible.
        x = per_day.index.to_timestamp() + pd.Timedelta(hours=5 * j)
        ax.vlines(x, 0, per_day.to_numpy(), color=colour[r.target], lw=1.2, alpha=0.9)
        ax.axhline(r.null_accounts_together / ever * 100, color=colour[r.target],
                   lw=0.8, ls="--", alpha=0.45)
    ax.set_title(f"{prefix}c{int(comm)} — {n_acc:,} accounts, {mean_posts:,.0f} posts per account "
                 f"on average")
    ax.set_ylabel("Accounts attacking that group\nthat day (% of those who ever do)",
                  fontsize=fs.TINY)
    ax.grid(axis="y")


def plot_synchrony(t: pd.DataFrame, d: pd.DataFrame, name: str, path: str) -> None:
    """Draw one panel per community: the share of the group's attackers active each day, against the null (dashed).

    :param t: [pd.DataFrame] Spikes table.
    :param d: [pd.DataFrame] Posts with their window.
    :param name: [str] Corpus.
    :param path: [str] Output file.
    """
    s = t.dropna(subset=["p_sync"]).copy()
    if s.empty:
        return
    hits = explode_groups(d[(~d["isControl"]) & d["hit"]]).dropna(subset=["community"])
    comms = sorted(s["community"].unique(),
                   key=lambda c: -s.loc[s["community"] == c, "max_accounts_together"].max())
    groups = sorted(s["target"].unique())
    colour = fs.group_colours(groups)
    fig, axes = plt.subplots(len(comms), 1, figsize=(11, 2.2 * len(comms) + 1.2), squeeze=False)
    for ax, comm in zip(axes[:, 0], comms):
        synchrony_panel(ax, s, d, hits, comm, colour)
    handles = [plt.Line2D([], [], color=colour[g], lw=2.4, label=g) for g in groups]
    axes[0, 0].legend(handles=handles, ncol=min(len(groups), 6),
                      loc="lower left", bbox_to_anchor=(0, 1.28))
    axes[-1, 0].set_xlabel("Day")
    fig.tight_layout()
    fs.save(fig, path,
            title=f"{fs.corpus_label(name)} — how much of a community attacks the same group on "
                  f"the same day",
            note=SYNC_NOTE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output of the corpus.")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--freq", default="D", help="Time window: D day, W week.")
    ap.add_argument("--min-accounts", type=int, default=10,
                    help="Accounts a community needs before it is analysed.")
    ap.add_argument("--min-hits", type=int, default=20,
                    help="Attacks on a group needed before its timing is read.")
    ap.add_argument("--n-null", type=int, default=5000)
    ap.add_argument("--timeline", default=None,
                    help="Corpus CSV with every post. Defaults to datasets/<corpus>_posts.csv. "
                         "Used only to measure how much of each community the pipeline reads.")
    ap.add_argument("--min-coverage", type=float, default=50.0,
                    help="Drop coordinated communities read below this share of their posts.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = Path(args.out_prefix)
    # Outputs go to serial_behaviour/; --out-prefix names only the corpus.
    csv_dir = base.parent / "serial_behaviour" / "csv"
    plot_dir = base.parent / "serial_behaviour" / "plots"
    for _d in (csv_dir, plot_dir, base.parent / "log"):
        _d.mkdir(parents=True, exist_ok=True)

    d = drop_low_coverage(load(args.input),
                          args.timeline or f"datasets/{Path(args.input).stem}_posts.csv",
                          args.min_coverage)
    d = windows(d, args.freq)
    name = Path(args.input).stem
    print(f"=== {name} | target spikes, {args.freq} windows ===")
    t = spikes(d, args.min_accounts, args.min_hits, args.n_null, args.seed)
    if t.empty:
        print("    no (community, group) cell has enough attacks")
        return
    sig = int((t["q_hhi"] < 0.05).sum())
    print(f"    {len(t)} cells tested, {sig} concentrated beyond the community's activity "
          f"(q<0.05)\n")
    print(t.head(12).round(3).to_string(index=False))
    t.to_csv(csv_dir / f"{base.name}_spikes.csv", index=False)
    print(f"\n    saved -> {csv_dir}/{base.name}_spikes.csv")
    plot_synchrony(t, d, name, str(plot_dir / f"{base.name}_synchrony.png"))


if __name__ == "__main__":
    main()

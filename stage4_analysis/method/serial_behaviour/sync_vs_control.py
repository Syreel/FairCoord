"""Test whether a community's attacks on a group are more synchronous and concentrated in time than matched controls'.
Usage: python stage4_analysis/method/serial_behaviour/sync_vs_control.py --input results/stage3_hate/uae_full.csv
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import benjamini_hochberg, drop_low_coverage, explode_groups, load  # noqa: E402

# Strata of attack days per account, to give the two sides the same activity.
BINS = np.array([1, 2, 3, 6])


def day_matrix(h: pd.DataFrame, lo: pd.Timestamp, n_days: int) -> np.ndarray:
    """Count the attacks per account and day of the period.

    :param h: [pd.DataFrame] Attacks with their day.
    :param lo: [pd.Timestamp] First day of the period.
    :param n_days: [int] Days of the period.
    :return: [np.ndarray] Attacks, accounts x days.
    """
    day = (h["day"] - lo).dt.days.to_numpy()
    users, row = np.unique(h["user"].to_numpy(), return_inverse=True)
    m = np.zeros((len(users), n_days), dtype=np.int32)
    np.add.at(m, (row, day), 1)
    return m


def stratum(m: np.ndarray) -> np.ndarray:
    """Assign each account to an activity stratum, from its number of attack days.

    :param m: [np.ndarray] Attacks, accounts x days.
    :return: [np.ndarray] Stratum of each account.
    """
    return np.searchsorted(BINS, (m > 0).sum(axis=1), side="right") - 1


def ci_time(counts: np.ndarray, n_days: int) -> np.ndarray:
    """Compute the concentration index of attacks over the days, on the last axis: 1 - H_MM / log D, with H the
    plug-in entropy of the daily shares, H_MM = H + (m - 1) / 2N its Miller-Madow correction (m days with an
    attack, N attacks) and D the days of the calendar.

    :param counts: [np.ndarray] Attacks per day.
    :param n_days: [int] Days of the calendar.
    :return: [np.ndarray] Concentration index.
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=-1)
    a = counts / n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(a > 0, a * np.log(a), 0.0).sum(axis=-1)
    m = (counts > 0).sum(axis=-1)
    return 1 - (h + (m - 1) / (2 * n)) / np.log(n_days)


def nulls(m: np.ndarray, n_null: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Compute synchrony and concentration of the same accounts with their timelines shifted circularly.
    Only the days with attacks move, so each shifted timeline is counted from them.

    :param m: [np.ndarray] Attacks per account (rows) and day (columns).
    :param n_null: [int] Shifted timelines.
    :param rng: [np.random.Generator] Random generator.
    :return: [tuple] Most distinct accounts on one day, and concentration index, per shifted timeline.
    """
    k, n = m.shape
    shifts = rng.integers(0, n, size=(n_null, k))
    acc, day = np.nonzero(m)
    cell = ((day[None, :] + shifts[:, acc]) % n + np.arange(n_null)[:, None] * n).ravel()
    present = np.bincount(cell, minlength=n_null * n).reshape(n_null, n)
    t = np.bincount(cell, weights=np.tile(m[acc, day], n_null), minlength=n_null * n).reshape(n_null, n)
    return present.max(axis=1), ci_time(t, n)


def z_scores(m: np.ndarray, n_null: int, rng: np.random.Generator) -> tuple[float, float]:
    """Compute synchrony (most distinct accounts on one day) and the concentration index of attacks over the days,
    each as a z-score against the same accounts with their timelines shifted circularly.

    :param m: [np.ndarray] Attacks, accounts x days.
    :param n_null: [int] Shifted timelines.
    :param rng: [np.random.Generator] Random generator.
    :return: [tuple] Z-score of synchrony and of the concentration index.
    """
    obs_sync = (m > 0).sum(axis=0).max()
    obs_conc = ci_time(m.sum(axis=0), m.shape[1])
    null_sync, null_conc = nulls(m, n_null, rng)
    z = lambda o, nl: (o - nl.mean()) / max(nl.std(), 1e-9)
    return z(obs_sync, null_sync), z(obs_conc, null_conc)


def can_vary(m: np.ndarray, n_null: int, rng: np.random.Generator, max_share: float = 0.95) -> np.ndarray:
    """Tell whether each statistic can vary for these accounts: not when one value fills at least `max_share` of the
    shifted timelines. Accounts attacking once each over years almost never meet on a day, so the maximum is 1
    whatever the alignment, and a z-score on it means nothing.

    :param m: [np.ndarray] Attacks, accounts x days.
    :param n_null: [int] Shifted timelines.
    :param rng: [np.random.Generator] Random generator.
    :param max_share: [float] Largest share of the timelines one value may fill.
    :return: [np.ndarray] Whether synchrony and the concentration index can vary.
    """
    out = []
    for x in nulls(m, n_null, rng):
        _, counts = np.unique(np.round(x, 9), return_counts=True)
        out.append(counts.max() / len(x) < max_share)
    return np.array(out)


def matched_draw(s_a: np.ndarray, s_b: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw as many accounts from each side, stratum by stratum.

    :param s_a: [np.ndarray] Strata of the first side.
    :param s_b: [np.ndarray] Strata of the second side.
    :param rng: [np.random.Generator] Random generator.
    :return: [tuple] Indices drawn from each side.
    """
    ia, ib = [], []
    for s in np.unique(np.concatenate([s_a, s_b])):
        a, b = np.flatnonzero(s_a == s), np.flatnonzero(s_b == s)
        n = min(len(a), len(b))
        ia.append(rng.choice(a, n, replace=False)); ib.append(rng.choice(b, n, replace=False))
    return np.concatenate(ia), np.concatenate(ib)


def matched_size(s_a: np.ndarray, s_b: np.ndarray) -> int:
    """Count the accounts a matched draw takes from each side.

    :param s_a: [np.ndarray] Strata of the first side.
    :param s_b: [np.ndarray] Strata of the second side.
    :return: [int] Accounts per side.
    """
    return int(sum(min((s_a == s).sum(), (s_b == s).sum()) for s in np.unique(s_a)))


def mean_difference(ma: np.ndarray, mb: np.ndarray, n_draws: int, n_null: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Average over matched draws z(side a) - z(side b), for synchrony and the concentration index.

    :param ma: [np.ndarray] Attacks of side a, accounts x days.
    :param mb: [np.ndarray] Attacks of side b, accounts x days.
    :param n_draws: [int] Matched draws.
    :param n_null: [int] Shifted timelines per z-score.
    :param rng: [np.random.Generator] Random generator.
    :return: [np.ndarray] Mean difference of synchrony and of the concentration index.
    """
    s_a, s_b = stratum(ma), stratum(mb)
    d = np.zeros((n_draws, 2))
    for i in range(n_draws):
        ia, ib = matched_draw(s_a, s_b, rng)
        d[i] = np.subtract(z_scores(ma[ia], n_null, rng), z_scores(mb[ib], n_null, rng))
    return d.mean(axis=0)


def test_pair(ma: np.ndarray, mb: np.ndarray, n_draws: int, n_null: int, n_perm: int,
              rng: np.random.Generator) -> dict:
    """Test the difference between the two sides against its null from shuffling the side labels within strata.
    Synchrony and the concentration index are read on the same draws and permutations.

    :param ma: [np.ndarray] Attacks of the coordinated accounts, accounts x days.
    :param mb: [np.ndarray] Attacks of the control accounts, accounts x days.
    :param n_draws: [int] Matched draws.
    :param n_null: [int] Shifted timelines per z-score.
    :param n_perm: [int] Label permutations.
    :param rng: [np.random.Generator] Generator of this cell.
    :return: [dict] Difference, one-sided p and null sd of each statistic.
    """
    obs = mean_difference(ma, mb, n_draws, n_null, rng)
    pool = np.vstack([ma, mb])
    s = stratum(pool)
    lab = np.r_[np.ones(len(ma), bool), np.zeros(len(mb), bool)]
    null = np.empty((n_perm, 2))
    for j in range(n_perm):
        perm = lab.copy()
        for v in np.unique(s):          # shuffle within strata: each side keeps its activity mix
            i = np.flatnonzero(s == v)
            perm[i] = rng.permutation(perm[i])
        null[j] = mean_difference(pool[perm], pool[~perm], n_draws, n_null, rng)
    p = ((null >= obs).sum(axis=0) + 1) / (n_perm + 1)       # one-sided: coordinated more aligned
    return {"diff_sync": obs[0], "p_sync": p[0], "null_sd_sync": null[:, 0].std(),
            "diff_ci": obs[1], "p_ci": p[1], "null_sd_ci": null[:, 1].std()}


def run_cell(job: tuple) -> tuple[int, dict]:
    """Test one cell, in a worker process.

    :param job: [tuple] Row index, the two attack matrices, n_draws, n_null, n_perm and the seed of the cell.
    :return: [tuple] Row index and the result of test_pair.
    """
    j, co, ct, n_draws, n_null, n_perm, seed = job
    return j, test_pair(co, ct, n_draws, n_null, n_perm, np.random.default_rng(seed))


def cells(d: pd.DataFrame, min_accounts: int, min_hits: int) -> list[dict]:
    """List each community and group with its attackers, and the control accounts attacking the same group within
    the community's period on it (first to last attack).

    :param d: [pd.DataFrame] Posts of common.load.
    :param min_accounts: [int] Accounts a community needs.
    :param min_hits: [int] Attacks a cell needs.
    :return: [list] One dict per cell with its period and the two attack matrices.
    """
    co = d[~d["isControl"]].dropna(subset=["community"])
    size = co.groupby("community")["user"].nunique()
    hits = explode_groups(d[d["hit"]])
    hits["day"] = pd.to_datetime(hits["created"], errors="coerce", format="mixed").dt.normalize()
    hits = hits.dropna(subset=["day"])
    out = []
    for (comm, g), h in hits[~hits["isControl"]].groupby(["community", "g"]):
        if size.get(comm, 0) < min_accounts or len(h) < min_hits:
            continue
        lo, hi = h["day"].min(), h["day"].max()
        n_days = (hi - lo).days + 1
        ct = hits[hits["isControl"] & (hits["g"] == g) & hits["day"].between(lo, hi)]
        out.append({"community": comm, "target": g, "days": n_days, "lo": lo,
                    "co": day_matrix(h, lo, n_days),
                    "ct": day_matrix(ct, lo, n_days) if len(ct) else np.zeros((0, n_days), np.int32)})
    return out


def screen(cell_list: list[dict], min_accounts: int, min_days: int, seed: int,
           n_draws: int, n_null: int, n_perm: int) -> tuple[list[dict], list[tuple]]:
    """Decide which cells can be tested: a period long enough, enough matched control attackers,
    and at least one statistic that can vary on a matched draw.

    :param cell_list: [list] Cells of cells().
    :param min_accounts: [int] Matched accounts a cell needs.
    :param min_days: [int] Days its period needs.
    :param seed: [int] Base seed; each cell derives its own from it and its position.
    :param n_draws: [int] Matched draws per test.
    :param n_null: [int] Shifted timelines per z-score.
    :param n_perm: [int] Label permutations per test.
    :return: [tuple] One row per cell, and the jobs of run_cell for the cells to test.
    """
    rows, jobs = [], []
    for i, c in enumerate(cell_list):
        k = matched_size(stratum(c["co"]), stratum(c["ct"])) if len(c["ct"]) else 0
        r = {"community": c["community"], "target": c["target"], "days": c["days"],
             "coord_attackers": len(c["co"]), "control_attackers": len(c["ct"]), "matched": k}
        if c["days"] < min_days:
            r["status"] = "period under min-days"
        elif k < min_accounts:
            r["status"] = "too few matched control attackers"
        else:
            # Guard on a matched draw, with its own generator so the test itself is unchanged.
            g = np.random.default_rng(seed * 1000 + i + 500_000)
            ia, ib = matched_draw(stratum(c["co"]), stratum(c["ct"]), g)
            ok_stat = can_vary(c["co"][ia], 200, g) & can_vary(c["ct"][ib], 200, g)
            r["sync_can_vary"], r["ci_can_vary"] = bool(ok_stat[0]), bool(ok_stat[1])
            if not ok_stat.any():
                r["status"] = "statistics cannot vary"
                rows.append(r)
                continue
            r["status"] = "tested"
            # One seed per cell: the result does not depend on --jobs or on the order of the cells.
            jobs.append((len(rows), c["co"], c["ct"], n_draws, n_null, n_perm, seed * 1000 + i))
        rows.append(r)
    return rows, jobs


def matched_ci(co: np.ndarray, ct: np.ndarray, n_draws: int, rng: np.random.Generator) -> tuple[float, float]:
    """Compute the concentration index of each side, averaged over matched draws (descriptive).

    :param co: [np.ndarray] Attacks per coordinated account and day.
    :param ct: [np.ndarray] Attacks per control account and day.
    :param n_draws: [int] Matched draws.
    :param rng: [np.random.Generator] Random generator.
    :return: [tuple] Mean concentration index of the coordinated and of the control side.
    """
    vals = []
    for _ in range(n_draws):
        ia, ib = matched_draw(stratum(co), stratum(ct), rng)
        vals.append((float(ci_time(co[ia].sum(0), co.shape[1])), float(ci_time(ct[ib].sum(0), co.shape[1]))))
    return tuple(np.mean(vals, axis=0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output, e.g. results/stage3_hate/uae_full.csv")
    ap.add_argument("--out-prefix", default=None, help="Defaults to results/stage4_analysis/<corpus>.")
    ap.add_argument("--timeline", default=None)
    ap.add_argument("--min-accounts", type=int, default=10, help="Project-wide; also the matched size.")
    ap.add_argument("--min-hits", type=int, default=20, help="As in target_spikes.py.")
    ap.add_argument("--min-days", type=int, default=30, help="Below a month the shifted null has no room.")
    ap.add_argument("--n-draws", type=int, default=10)
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16, help="Cells tested in parallel.")
    args = ap.parse_args()

    base = Path(args.input).stem
    d = drop_low_coverage(load(args.input), args.timeline or f"datasets/{base}_posts.csv")
    rows, jobs = screen(cells(d, args.min_accounts, args.min_hits), args.min_accounts,
                        args.min_days, args.seed, args.n_draws, args.n_null, args.n_perm)
    mats = {job[0]: (job[1], job[2]) for job in jobs}
    with Pool(args.jobs) as pool:
        for j, res in pool.imap_unordered(run_cell, jobs):
            # A statistic that cannot vary in this cell gives no p-value.
            for st in ("sync", "ci"):
                if not rows[j][f"{st}_can_vary"]:
                    res = {**res, f"diff_{st}": np.nan, f"p_{st}": np.nan}
            rows[j].update(res)
            r = rows[j]
            # Its own generator: the descriptive values leave the test unchanged.
            r["ci_matched_coordinated"], r["ci_matched_control"] = matched_ci(
                *mats[j], args.n_draws, np.random.default_rng(args.seed * 1000 + j + 900_000))
            print(f"  c{int(r['community'])} {r['target']}: sync p {r['p_sync']:.3f}, CI p {r['p_ci']:.3f}", flush=True)
    t = pd.DataFrame(rows)
    ok = t["status"] == "tested"
    for s in ("sync", "ci"):
        m = ok & t.get(f"p_{s}", pd.Series(np.nan, index=t.index)).notna()
        if m.any():
            t.loc[m, f"q_{s}"] = benjamini_hochberg(t.loc[m, f"p_{s}"].to_numpy())
    out = Path(args.out_prefix or f"results/stage4_analysis/{base}")
    csv = out.parent / "serial_behaviour" / "csv" / f"{out.name}_sync_vs_control.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(csv, index=False)
    print(f"{int(ok.sum())} of {len(t)} cells tested -> {csv}")


if __name__ == "__main__":
    main()

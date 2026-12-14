"""Test whether a community attacks a group regularly (monthly recurrence, weekly rhythm) or in bursts.
Usage: python stage4_analysis/method/serial_behaviour/attack_regularity.py --input results/stage3_hate/uae_full.csv --out-prefix results/stage4_analysis/uae_full
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import benjamini_hochberg, drop_low_coverage, explode_groups, load  # noqa: E402
from target_spikes import windows  # noqa: E402


def burstiness(day_numbers: np.ndarray) -> tuple[float, float]:
    """Compute the burstiness B = (sigma - mu) / (sigma + mu) of the gaps between consecutive attack days:
    -1 periodic, about 0 random, towards +1 bursty.

    :param day_numbers: [np.ndarray] Calendar day of each attack day.
    :return: [tuple] B and the mean gap in days, NaN with fewer than two attack days.
    """
    if len(day_numbers) < 2:
        return np.nan, np.nan
    gaps = np.diff(np.sort(day_numbers)).astype(float)
    mu, sd = gaps.mean(), gaps.std()
    return (float((sd - mu) / (sd + mu)) if sd + mu > 0 else np.nan), float(mu)


def acf_lags(x: np.ndarray, lags=(6, 7, 8)) -> np.ndarray:
    """Compute the autocorrelation of each row of `x` at the given lags.

    :param x: [np.ndarray] Series on the full calendar, one per row.
    :param lags: [tuple] Lags in days.
    :return: [np.ndarray] Autocorrelation, rows x lags.
    """
    x = np.atleast_2d(x).astype(float)
    x = x - x.mean(axis=1, keepdims=True)
    den = (x ** 2).sum(axis=1)
    out = np.stack([(x[:, :-L] * x[:, L:]).sum(axis=1) for L in lags], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return out / den[:, None]


def two_sided(null: np.ndarray, obs: float) -> float:
    """Compute the two-sided p as twice the smaller tail.

    :param null: [np.ndarray] Statistic under each null draw.
    :param obs: [float] Observed statistic.
    :return: [float] P-value.
    """
    return float(min(1.0, 2 * min((null >= obs).mean(), (null <= obs).mean())))


def regularity_cell(k: np.ndarray, day_number: np.ndarray, month_id: np.ndarray, p: np.ndarray,
                    n_null: int, rng: np.random.Generator) -> dict:
    """Measure the regularity of one cell: monthly recurrence (two-sided) and a weekly peak in the autocorrelation
    (one-sided), against the same attacks spread over the active days in proportion to activity; burstiness is
    descriptive. Both tests read the same null draws.

    :param k: [np.ndarray] Attacks per active day.
    :param day_number: [np.ndarray] Calendar day of each active day, sorted.
    :param month_id: [np.ndarray] Month of each active day.
    :param p: [np.ndarray] Null probability of each active day.
    :param n_null: [int] Null draws.
    :param rng: [np.random.Generator] Random generator.
    :return: [dict] Every measure of the cell.
    """
    K = int(k.sum())
    draw = rng.multinomial(K, p, size=n_null)
    # Monthly recurrence: active months (months with any activity) in which the group is attacked.
    starts = np.flatnonzero(np.r_[True, month_id[1:] != month_id[:-1]])
    obs_rec = float((np.add.reduceat(k, starts) > 0).mean())
    null_rec = (np.add.reduceat(draw, starts, axis=1) > 0).mean(axis=1)
    # Weekly periodicity on the full calendar, inactive days included as zeros. The statistic is
    # the lag-7 peak over lags 6 and 8: a multi-day burst or a long campaign raises all three.
    span = day_number - day_number[0]
    cal = np.zeros(int(span[-1]) + 1)
    cal[span] = k
    a6, a7, a8 = acf_lags(cal)[0]
    cal_null = np.zeros((n_null, len(cal)))
    cal_null[:, span] = draw
    an = acf_lags(cal_null)
    peak_null = an[:, 1] - (an[:, 0] + an[:, 2]) / 2
    obs_peak = a7 - (a6 + a8) / 2
    b, mu = burstiness(day_number[k > 0])
    b_null = [burstiness(day_number[row > 0])[0] for row in draw]
    return {"n_attacks": K, "n_attack_days": int((k > 0).sum()), "mean_gap": mu,
            "B": b, "B_null_mean": float(np.nanmean(b_null)),
            "active_months": len(starts), "monthly_recurrence": obs_rec,
            "recurrence_null_mean": float(null_rec.mean()), "p_rec": two_sided(null_rec, obs_rec),
            "lag7_acf": float(a7), "lag7_peak": float(obs_peak),
            "lag7_peak_null_mean": float(np.nanmean(peak_null)),
            "p_week": float((peak_null >= obs_peak).mean()) if np.isfinite(obs_peak) else np.nan}


def regularity(d: pd.DataFrame, min_accounts: int, min_hits: int, n_null: int,
               rng: np.random.Generator) -> pd.DataFrame:
    """Measure the regularity of each community and group with at least `min_hits` attacks, as target_spikes.spikes.

    :param d: [pd.DataFrame] Posts of common.load with their day.
    :param min_accounts: [int] Accounts a community needs.
    :param min_hits: [int] Attacks a cell needs.
    :param n_null: [int] Null draws.
    :param rng: [np.random.Generator] Random generator.
    :return: [pd.DataFrame] One row per cell, with q-values.
    """
    co = d[~d["isControl"]].dropna(subset=["community"])
    size = co.groupby("community")["user"].nunique()
    co = co[co["community"].isin(size[size >= min_accounts].index)]
    hits = explode_groups(co[co["hit"]])
    rows = []
    for comm, act in co.groupby("community"):
        base = act.groupby("w").size()
        base = base[base > 0]
        if len(base) < 3:
            continue
        p = (base / base.sum()).to_numpy()
        day_number = np.array([w.ordinal for w in base.index])
        month_id = np.array([w.year * 12 + w.month for w in base.index])
        for g, gh in hits[hits["community"] == comm].groupby("g"):
            k = gh.groupby("w").size().reindex(base.index, fill_value=0).to_numpy()
            if k.sum() < min_hits:
                continue
            rows.append({"community": f"c{int(float(comm))}", "group": g,
                         **regularity_cell(k, day_number, month_id, p, n_null, rng)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_rec"] = benjamini_hochberg(out["p_rec"].to_numpy())
    ok = out["p_week"].notna()
    out.loc[ok, "q_week"] = benjamini_hochberg(out.loc[ok, "p_week"].to_numpy())
    return out


def summarise(csv_dir: Path) -> pd.DataFrame:
    """Count, per operation, the cells with a significant monthly recurrence (by direction) and with a weekly
    rhythm, and the median burstiness and recurrence against their nulls. A weekly rhythm needs both a
    significant lag-7 peak and a positive lag-7 autocorrelation: a negative one means the attacks avoid recurring
    at a week's distance, however much it stands out from lags 6 and 8.

    :param csv_dir: [Path] Folder of the <operation>_full_regularity.csv files.
    :return: [pd.DataFrame] One row per operation.
    """
    rows = []
    for f in sorted(csv_dir.glob("*_full_regularity.csv")):
        t = pd.read_csv(f)
        sig = t["q_rec"] < 0.05
        rows.append({"operation": f.name.replace("_full_regularity.csv", ""), "cells": len(t),
                     "more_recurrent": int((sig & (t["monthly_recurrence"] > t["recurrence_null_mean"])).sum()),
                     "less_recurrent": int((sig & (t["monthly_recurrence"] < t["recurrence_null_mean"])).sum()),
                     "weekly": int(((t["q_week"] < 0.05) & (t["lag7_acf"] > 0)).sum()),
                     "median_B": t["B"].median(), "median_B_null": t["B_null_mean"].median(),
                     "median_recurrence": t["monthly_recurrence"].median(),
                     "median_recurrence_null": t["recurrence_null_mean"].median()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="Stage-3 output of one corpus.")
    ap.add_argument("--out-prefix", help="results/stage4_analysis/<corpus>_full")
    ap.add_argument("--summary", action="store_true",
                    help="Only summarise the existing *_full_regularity.csv per operation.")
    ap.add_argument("--csv-dir", default="results/stage4_analysis/serial_behaviour/csv")
    ap.add_argument("--min-accounts", type=int, default=10)
    ap.add_argument("--min-hits", type=int, default=20)
    ap.add_argument("--n-null", type=int, default=5000)
    ap.add_argument("--timeline", default=None)
    ap.add_argument("--min-coverage", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    csv_dir = Path(args.csv_dir)
    if args.summary:
        s = summarise(csv_dir)
        s.to_csv(csv_dir / "regularity_summary.csv", index=False)
        print(s.round(3).to_string(index=False) + f"\n-> {csv_dir}/regularity_summary.csv")
        return
    d = drop_low_coverage(load(args.input),
                          args.timeline or f"datasets/{Path(args.input).stem}_posts.csv",
                          args.min_coverage)
    t = regularity(windows(d, "D"), args.min_accounts, args.min_hits, args.n_null,
                   np.random.default_rng(args.seed))
    out = csv_dir / f"{Path(args.out_prefix).name}_regularity.csv"
    t.insert(0, "operation", Path(args.input).stem.replace("_full", ""))
    t.to_csv(out, index=False)
    print(t.round(3).to_string(index=False) + f"\n-> {out}")


if __name__ == "__main__":
    main()

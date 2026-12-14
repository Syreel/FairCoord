"""Check that sync_vs_control.py rejects only when it should, on synthetic scenarios and on control placebos.
Usage: python stage4_analysis/benchmarks/synthetic_and_placebo/sync_vs_control_check.py synthetic | placebo --input <stage-3 csv> ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method/serial_behaviour"))
from common import drop_low_coverage, load  # noqa: E402
from sync_vs_control import can_vary, cells, matched_draw, matched_size, run_cell, stratum, test_pair  # noqa: E402


def accounts(n: int, n_days: int, mean_days: float, rng: np.random.Generator,
             shared: np.ndarray | None = None, share: float = 0.0) -> np.ndarray:
    """Simulate accounts attacking on a geometric number of random days; a `share` of them also attack on one of
    the `shared` days.

    :param n: [int] Accounts.
    :param n_days: [int] Days of the period.
    :param mean_days: [float] Mean attack days per account.
    :param rng: [np.random.Generator] Random generator.
    :param shared: [np.ndarray | None] Shared days.
    :param share: [float] Share of the accounts that also attack on a shared day.
    :return: [np.ndarray] Attacks, accounts x days.
    """
    m = np.zeros((n, n_days), dtype=np.int32)
    for i in range(n):
        k = min(rng.geometric(1 / mean_days), n_days)
        m[i, rng.choice(n_days, k, replace=False)] += 1
        if shared is not None and rng.random() < share:
            m[i, rng.choice(shared)] += 1
    return m


def make(name: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the two sides of a scenario: no effect (both sides alike), volume only (one side attacks on many more
    days, at random times), and effects of different strength (part of one side attacks on shared days).

    :param name: [str] Scenario.
    :param rng: [np.random.Generator] Random generator.
    :return: [tuple] Attacks of the two sides, accounts x days.
    """
    n_days = 200
    if name == "strong volume":       # closer to the corpora: coordinated accounts attack on far more days
        return accounts(40, n_days, 10, rng), accounts(200, n_days, 1.2, rng)
    if name == "weak effect":         # a fifth of one side on one shared day
        return (accounts(40, n_days, 2, rng, shared=np.array([50]), share=0.2),
                accounts(80, n_days, 2, rng))
    if name == "no effect":
        return accounts(40, n_days, 2, rng), accounts(80, n_days, 2, rng)
    if name == "volume only":
        return accounts(40, n_days, 6, rng), accounts(80, n_days, 1.5, rng)
    return (accounts(40, n_days, 2, rng, shared=np.array([50, 120]), share=0.5),
            accounts(80, n_days, 2, rng))


def replicate(job: tuple) -> tuple:
    """Simulate and test one replicate of a scenario, in a worker process.

    :param job: [tuple] Scenario, seed, n_draws, n_null and n_perm.
    :return: [tuple] Scenario, p of synchrony and p of the concentration index.
    """
    name, seed, n_draws, n_null, n_perm = job
    rng = np.random.default_rng(seed)
    a, b = make(name, rng)
    if matched_size(stratum(a), stratum(b)) < 10:
        return name, np.nan, np.nan
    r = test_pair(a, b, n_draws, n_null, n_perm, rng)
    return name, r["p_sync"], r["p_ci"]


def synthetic(args) -> None:
    """Measure the rejection rates of each scenario over many replicates.

    :param args: [argparse.Namespace] Command-line arguments.
    """
    from multiprocessing import Pool
    names = ["no effect", "volume only", "strong volume", "weak effect", "true effect"]
    jobs = [(n, args.seed * 100_000 + i * 10 + j, args.n_draws, args.n_null, args.n_perm)
            for j, n in enumerate(names) for i in range(args.reps)]
    with Pool(args.jobs) as pool:      # each replicate has its own seed: the result does not depend on --jobs
        res = pd.DataFrame(pool.map(replicate, jobs), columns=["scenario", "p_sync", "p_ci"]).dropna()
    t = res.groupby("scenario", sort=False).agg(replicates=("p_sync", "size"),
                                                rejected_sync=("p_sync", lambda p: (p < .05).mean()),
                                                rejected_ci=("p_ci", lambda p: (p < .05).mean())).reset_index()
    t.to_csv(args.out, index=False)
    print(t.to_string(index=False) + f"\n-> {args.out}")


def placebo(args, path: str, first: bool) -> None:
    """Test two disjoint halves of each cell's control attackers against each other: the test must not tell them
    apart.

    :param args: [argparse.Namespace] Command-line arguments.
    :param path: [str] Stage-3 output of a corpus.
    :param first: [bool] Whether to start the output file rather than append to it.
    """
    from multiprocessing import Pool
    rng = np.random.default_rng(args.seed)
    base = Path(path).stem
    d = drop_low_coverage(load(path), f"datasets/{base}_posts.csv")
    meta, jobs = [], []
    for i, c in enumerate(cells(d, 10, 20)):
        ct = c["ct"]
        if c["days"] < 30 or len(ct) < 20:
            continue
        half = rng.permutation(len(ct))
        a, b = ct[half[: len(ct) // 2]], ct[half[len(ct) // 2:]]
        if matched_size(stratum(a), stratum(b)) < 10:
            continue
        # Same guard as the test: skip halves whose statistics cannot vary.
        g = np.random.default_rng(args.seed * 1000 + i + 500_000)
        ia, ib = matched_draw(stratum(a), stratum(b), g)
        if not (can_vary(a[ia], 200, g) & can_vary(b[ib], 200, g)).all():
            continue
        jobs.append((len(meta), a, b, args.n_draws, args.n_null, args.n_perm, args.seed * 1000 + i))
        meta.append({"corpus": base, "community": c["community"], "target": c["target"],
                     "control_attackers": len(ct)})
    with Pool(args.jobs) as pool:
        for j, r in pool.imap_unordered(run_cell, jobs):
            meta[j].update(r)
    t = pd.DataFrame(meta)
    out = Path(args.out)
    t.to_csv(out, mode="w" if first else "a", header=first, index=False)
    if len(t):
        print(f"{base}: {len(t)} cells; rejected at 0.05: sync {(t.p_sync < .05).mean():.2f}, "
              f"CI {(t.p_ci < .05).mean():.2f} -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["synthetic", "placebo"])
    ap.add_argument("--input", nargs="+", help="placebo: stage-3 output of each corpus, written to one file")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n-draws", type=int, default=10)
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--n-perm", type=int, default=99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16, help="Processes for the synthetic replicates.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.step == "synthetic":
        args.out = args.out or "results/stage4_analysis/benchmarks/sync_vs_control_synthetic.csv"
        synthetic(args)
    else:
        args.out = args.out or "results/stage4_analysis/benchmarks/sync_vs_control_placebo.csv"
        for k, path in enumerate(args.input):
            placebo(args, path, k == 0)


if __name__ == "__main__":
    main()

"""Check attack_regularity.py on synthetic cells: periodic, bursty, and Poisson cells drawn from the null.
Usage: python stage4_analysis/benchmarks/synthetic_and_placebo/attack_regularity_synthetic.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method/serial_behaviour"))
from attack_regularity import regularity_cell  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--attacks", type=int, default=50)
    ap.add_argument("--poisson-cells", type=int, default=1000)
    ap.add_argument("--n-null", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stage4_analysis/benchmarks/attack_regularity_synthetic.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cal = pd.period_range("2018-01-01", periods=args.days, freq="D")
    day = np.array([w.ordinal for w in cal])
    month = np.array([w.year * 12 + w.month for w in cal])
    flat = np.full(args.days, 1 / args.days)
    # Weekly rhythm in the activity: weekends three times as busy. The null keeps it, so the
    # weekly test must not fire on it.
    w = np.where(np.array([x.dayofweek for x in cal]) >= 5, 3.0, 1.0)
    weekly = w / w.sum()

    # Burstiness B should be about -1 on periodic cells, 0 on Poisson cells and positive on bursty ones; on Poisson
    # cells the tests should reject near the nominal 5%.
    rows = []

    def run(case: str, k: np.ndarray, p: np.ndarray) -> None:
        """Measure one synthetic cell and keep its row."""
        rows.append({"case": case, **regularity_cell(k, day, month, p, args.n_null, rng)})

    periodic = np.zeros(args.days, int)
    periodic[::7] = 1
    run("periodic, every 7 days", periodic, flat)
    # Sparse periodic cell: with few attacks per month the null leaves months empty, so here a
    # higher recurrence than chance is reachable; with many it is not.
    sparse = np.zeros(args.days, int)
    sparse[::30] = 1
    run("periodic, every 30 days", sparse, flat)
    bursty = np.zeros(args.days, int)
    for start in rng.choice(args.days - 3, size=5, replace=False):
        np.add.at(bursty, start + rng.integers(0, 3, size=args.attacks // 5), 1)
    run("bursty, 5 bursts of 3 days", bursty, flat)
    for name, p in (("Poisson, flat activity", flat), ("Poisson, weekly activity", weekly)):
        for _ in range(args.poisson_cells):
            run(name, rng.multinomial(args.attacks, p), p)

    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    summary = t.groupby("case", sort=False).agg(
        cells=("B", "size"), B=("B", "median"), B_null=("B_null_mean", "median"),
        recurrence=("monthly_recurrence", "median"), recurrence_null=("recurrence_null_mean", "median"),
        lag7_peak=("lag7_peak", "median"),
        reject_rec=("p_rec", lambda s: (s < 0.05).mean()),
        reject_week=("p_week", lambda s: (s < 0.05).mean()))
    summary.to_csv(args.out.replace(".csv", "_summary.csv"))
    print(summary.round(3).to_string() + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

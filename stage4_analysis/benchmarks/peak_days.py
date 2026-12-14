"""Date the peak of every synchronous cell, the day with the most distinct accounts attacking the group.
Usage: python stage4_analysis/benchmarks/peak_days.py [--out results/stage4_analysis/benchmarks/peak_days.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage4_analysis/method"))
sys.path.insert(0, str(ROOT / "stage4_analysis/method/serial_behaviour"))
sys.path.insert(0, str(ROOT / "plotting"))
from common import drop_low_coverage, explode_groups, load  # noqa: E402
from target_spikes import windows  # noqa: E402


def main() -> None:
    """Date the peak of every synchronous cell (q_sync < 0.05), which <op>_full_spikes.csv counts but does not date,
    and write one row per cell; the counts must equal its max_accounts_together."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--out", default="results/stage4_analysis/benchmarks/peak_days.csv")
    args = ap.parse_args()

    rows = []
    for op in ["venezuela1", "ecuador", "uae", "iran1"]:
        d = windows(drop_low_coverage(load(f"{args.hate_dir}/{op}_full.csv"), f"datasets/{op}_full_posts.csv", 50.0), "D")
        hits = explode_groups(d[~d["isControl"] & d["hit"]])           # one row per (attack, group)
        hits["c"] = "c" + hits["community"].astype("Int64").astype(str)
        sp = pd.read_csv(f"results/stage4_analysis/serial_behaviour/csv/{op}_full_spikes.csv")
        sp["c"] = "c" + sp["community"].astype(str).str.replace("c", "").astype(float).astype(int).astype(str)
        for _, r in sp[sp.q_sync < 0.05].iterrows():
            h = hits[(hits.c == r.c) & (hits.g == r.target)]
            acc = h.groupby("w")["user"].nunique()
            day = acc.idxmax()
            assert acc.max() == r.max_accounts_together, (op, r.c, r.target)   # same statistic as the csv
            rows.append({"operation": op, "community": r.c, "group": r.target, "peak_day": str(day),
                         "accounts": int(acc.max()), "expected": r.null_accounts_together,
                         "attacks_cell": len(h), "attacks_peak_day": int((h.w == day).sum())})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"{len(rows)} synchronous cells -> {args.out}")


if __name__ == "__main__":
    main()

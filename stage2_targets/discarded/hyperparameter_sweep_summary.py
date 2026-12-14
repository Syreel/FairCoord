"""Summarise the target-model sweep: mean val F1 over six groups per run, then mean and sd across seeds per setting.
Usage: python stage2_targets/discarded/hyperparameter_sweep_summary.py \\
           --sweep-dir results/models/hyperparameter_sweep --out results/stage2_targets/discarded/xlmr_target_sweep.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

EXCLUDED = {"disabled people", "indigenous people"}
# lr1e-5_wu0.1_s42 -> config "lr1e-5_wu0.1", seed 42
RUN_RE = re.compile(r"^(?P<config>.+)_s(?P<seed>\d+)$")
# Below this mean F1 a run has collapsed to a constant output; such runs are counted, not silently averaged in.
COLLAPSE_F1 = 30.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = []
    for run_dir in sorted(Path(args.sweep_dir).iterdir()):
        report_path = run_dir / "val_report.csv"
        if not report_path.exists():
            continue
        df = pd.read_csv(report_path)
        df = df[~df["group"].isin(EXCLUDED)]
        m = RUN_RE.match(run_dir.name)
        runs.append({
            "config": m.group("config") if m else run_dir.name,
            "seed": int(m.group("seed")) if m else -1,
            "mean_F1": df["F1"].mean(),
        })

    per_run = pd.DataFrame(runs)
    if per_run.empty:
        print("No val_report.csv found under", args.sweep_dir)
        return
    per_run["collapsed"] = per_run["mean_F1"] < COLLAPSE_F1

    summary = (per_run.groupby("config")
               .agg(n_seeds=("seed", "count"),
                    mean_F1=("mean_F1", "mean"),
                    sd_F1=("mean_F1", "std"),
                    min_F1=("mean_F1", "min"),
                    max_F1=("mean_F1", "max"),
                    n_collapsed=("collapsed", "sum"))
               .reset_index()
               .sort_values("mean_F1", ascending=False))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    per_run.sort_values(["config", "seed"]).to_csv(
        Path(args.out).with_name(Path(args.out).stem + "_per_run.csv"), index=False)

    print("=== per run ===")
    print(per_run.sort_values(["config", "seed"]).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\n=== per config, across seeds ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    healthy = summary[summary["n_collapsed"] == 0]
    if len(healthy) > 1:
        gap = healthy["mean_F1"].max() - healthy["mean_F1"].min()
        worst_sd = healthy["sd_F1"].max()
        print(f"\nSpread between non-collapsing configs: {gap:.2f} F1 points; "
              f"largest within-config sd across seeds: {worst_sd:.2f}.")
        print("A gap smaller than that sd is not a ranking." if gap < worst_sd
              else "The gap exceeds within-config noise, so the ordering carries signal.")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()

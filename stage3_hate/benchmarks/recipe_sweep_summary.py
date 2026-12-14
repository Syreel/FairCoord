"""Summarise the stage-3 hyperparameter check: validation AP after each epoch per setting and seed, and its mean.
Usage: python stage3_hate/benchmarks/recipe_sweep_summary.py --work-dir results/stage3_hate/benchmarks/hyperparameter_sweep
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default="results/stage3_hate/benchmarks/hyperparameter_sweep")
    ap.add_argument("--out", default="results/stage3_hate/benchmarks/hyperparameter_sweep.csv")
    args = ap.parse_args()

    rows = []
    for f in sorted(Path(args.work_dir).glob("*/report.json")):
        r = json.load(open(f))
        for epoch, v in r.get("ap_by_epoch", {}).items():
            rows.append({"language": r.get("language") or "all", "lr": r["lr"], "warmup": r["warmup_ratio"],
                         "seed": r["seed"], "epoch": int(epoch), "ap": 100 * v})
    if not rows:
        raise SystemExit(f"no report with per-epoch AP under {args.work_dir}")
    d = pd.DataFrame(rows)
    d.to_csv(args.out, index=False)
    keys = ["language", "lr", "warmup", "epoch"]
    mean = d.groupby(keys)["ap"].agg(["mean", "min", "max", "count"]).reset_index()
    for lang, g in mean.groupby("language"):
        print(f"\n=== {lang} ===")
        print(g.sort_values("mean", ascending=False).head(10).round(2).to_string(index=False))
        a = g[(g.lr == 1e-5) & (g.warmup == 0.1) & (g.epoch == 3)]
        best = g.loc[g["mean"].idxmax()]
        if len(a):
            a = a.iloc[0]
            print(f"chosen recipe (lr 1e-5, warmup 0.1, epoch 3): {a['mean']:.2f} (seeds {a['min']:.2f}-{a['max']:.2f})")
        print(f"best: lr {best.lr:g}, warmup {best.warmup:g}, epoch {int(best.epoch)}: {best['mean']:.2f} "
              f"(seeds {best['min']:.2f}-{best['max']:.2f})")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

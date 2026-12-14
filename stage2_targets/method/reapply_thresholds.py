"""Rewrite the stage-2 decisions from the saved probabilities with the thresholds of the model that scored each post.
Usage: python stage2_targets/method/reapply_thresholds.py --targets-csv results/stage2_targets/iran1_full.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from target_model import GROUPS, load_thresholds, prob_column  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets-csv", required=True, help="Stage-2 file of an operation.")
    ap.add_argument("--models-dir", default="results/models")
    ap.add_argument("--out", default=None, help="Defaults to overwriting --targets-csv.")
    args = ap.parse_args()

    d = pd.read_csv(args.targets_csv, low_memory=False)
    before = int((d["n_groups"] > 0).sum())

    # A merged file mixes the models of the languages: each block of rows takes the thresholds of its own model.
    hits = pd.DataFrame(False, index=d.index, columns=GROUPS)
    for model, rows in d.groupby("target_model"):
        thr = load_thresholds(Path(args.models_dir) / model)
        tuned = ", ".join(f"{g} {thr[g]:.2f}" for g in GROUPS if thr[g] != 0.5)
        print(f"  {model}: {len(rows):,} posts, thresholds {tuned or 'all 0.50'}")
        for g in GROUPS:
            hits.loc[rows.index, g] = rows[prob_column(g)] >= thr[g]

    d["groups"] = ["|".join(g for g, hit in zip(GROUPS, row) if hit) for row in hits.to_numpy()]
    d["n_groups"] = hits.sum(axis=1).astype(int)
    out = args.out or args.targets_csv
    d.to_csv(out, index=False)
    after = int((d["n_groups"] > 0).sum())
    print(f"selected {before:,} -> {after:,} posts ({after - before:+,}) -> {out}")
    for g in GROUPS:
        if hits[g].any():
            print(f"    {g:18s} {int(hits[g].sum()):,}")


if __name__ == "__main__":
    main()

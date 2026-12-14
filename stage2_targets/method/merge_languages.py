"""Merge the stage-2 outputs of the languages of an operation into one file, each row with its model.
Usage: python stage2_targets/method/merge_languages.py --out results/stage2_targets/venezuela1_full.csv \\
           results/stage2_targets/by_language/venezuela1_full_*.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from target_model import MODEL_BY_LANG  # noqa: E402


def merge_languages(paths: list[str], out: Path) -> None:
    """Concatenate the outputs of the languages, drop repeated post ids and stamp each row with its model.

    :param paths: [list] Output files, one per language.
    :param out: [Path] Merged file to write.
    """
    full = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    before = len(full)
    full = full.drop_duplicates(subset="id")
    if before != len(full):
        print(f"dropped {before - len(full):,} duplicate ids across runs")
    full["target_model"] = full["language"].map(MODEL_BY_LANG)
    unknown = full["target_model"].isna().sum()
    if unknown:
        raise SystemExit(f"{unknown:,} rows in a language with no allocated model")
    out.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out, index=False)
    print(f"{len(full):,} posts from {len(paths)} runs -> {out}")
    print(full.groupby(["language", "target_model"])
              .agg(posts=("id", "size"), selected=("n_groups", lambda s: int((s > 0).sum())))
              .to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="Per-language outputs of run_target_detection.py.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    merge_languages(args.paths, Path(args.out))


if __name__ == "__main__":
    main()

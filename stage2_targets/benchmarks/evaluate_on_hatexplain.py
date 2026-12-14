"""Score a saved target model on a split of HateXplain with its own thresholds: precision, recall and F1 per group.
Usage: python stage2_targets/benchmarks/evaluate_on_hatexplain.py --split test   (results/stage2_targets/benchmarks)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from finetune_xlmr_target import build_labels, per_group_f1  # noqa: E402
from target_model import GROUPS, REPORTABLE, load_thresholds, predict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="results/models/xlmr_target")
    ap.add_argument("--dataset", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--min-agree", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/stage2_targets/benchmarks/hatexplain_{split}_report.csv")
    args = ap.parse_args()

    saved = load_thresholds(args.model_dir)
    thresholds = np.array([saved[g] for g in GROUPS])
    print(f"thresholds loaded from {args.model_dir} (tuned on val, not on {args.split})")

    data = json.load(open(args.dataset))
    ids = json.load(open(args.divisions))[args.split]
    texts, labels = build_labels(data, ids, args.min_agree)
    print(f"scoring {len(texts)} posts from split '{args.split}'")

    probs = 1 / (1 + np.exp(-predict(texts, args.model_dir, args.batch_size, output="logits")))

    df = pd.DataFrame(per_group_f1(probs, labels, thresholds)).sort_values("F1", ascending=False)
    out = Path(args.out.format(split=args.split))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\n=== {args.split} ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    comparable = df[df["group"].isin(REPORTABLE)]
    print(f"\nmean F1 over the 6 groups comparable to the lexicon: {comparable['F1'].mean():.2f}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()

"""Compute the AUC on Davidson of hate against the rest and against offensive tweets, for models never trained on it.
Usage: python stage3_hate/benchmarks/davidson_by_model.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "classification_fairness"))
from chain_fairness import ONE_STEP, auc, published_probabilities, published_scores  # noqa: E402
from ensemble_model import class_index  # noqa: E402

MODELS = [("xlmr_hate (HateXplain only)", "results/models/xlmr_hate", "hatespeech"),
          ("BERT-HateXplain", "Hate-speech-CNERG/bert-base-uncased-hatexplain", "hate speech")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--davidson", default="resources/hatexplain/davidson.csv")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/stage3_hate/benchmarks/davidson_by_model.csv")
    args = ap.parse_args()

    d = pd.read_csv(args.davidson)
    texts = d["tweet"].astype(str).tolist()
    hate, off = (d["class"] == 0).to_numpy(), (d["class"] == 1).to_numpy()
    print(f"Davidson: {len(d):,} tweets, {hate.sum():,} hate, {off.sum():,} offensive")

    scores = {label: published_scores(texts, path, pos, args.batch_size)[0] for label, path, pos in MODELS}
    p, config = published_probabilities(texts, ONE_STEP, args.batch_size)
    scores["Twitter-RoBERTa large, SuperTweetEval"] = 1 - p[:, class_index(config, "not_hate")]

    keep = hate | off
    rows = [{"model": m, "auc_hate_vs_rest": auc(s, hate), "auc_hate_vs_offensive": auc(s[keep], hate[keep])}
            for m, s in scores.items()]
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print("\n" + out.round(3).to_string(index=False) + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

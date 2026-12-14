"""Compare the English target model with cardiffnlp on the target categories of the hateful tweets of SuperTweetEval.
Usage: python stage2_targets/benchmarks/supertweeteval_target.py --split validation test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from target_model import GROUPS, f1, load_model, load_thresholds, predict_loaded  # noqa: E402

# Label ids of TweetHate (resources/supertweeteval/map.txt) and the categories of the reportable groups.
LABELS = ["hate_gender", "hate_race", "hate_sexuality", "hate_religion", "hate_origin",
          "hate_disability", "hate_age", "not_hate"]
OURS_TO_CAT = {"women": "hate_gender", "black people": "hate_race", "gay people": "hate_sexuality",
               "Muslims": "hate_religion", "jews": "hate_religion", "immigrants": "hate_origin"}
CATS = ["hate_gender", "hate_race", "hate_sexuality", "hate_religion", "hate_origin"]


def score_split(split: str, args: argparse.Namespace, ours: tuple, cardiff: tuple) -> None:
    """Score both models on the hateful tweets of one split and write its csv.

    :param split: [str] validation or test.
    :param args: [argparse.Namespace] Options.
    :param ours: [tuple] Tokenizer, model and device of the target model.
    :param cardiff: [tuple] Tokenizer, model and device of the cardiffnlp model.
    """
    d = pd.read_json(args.data.format(split=split), lines=True)
    d = d[d["gold_label"] != LABELS.index("not_hate")].reset_index(drop=True)
    gold = np.array(LABELS)[d["gold_label"].to_numpy()]
    texts = d["text"].astype(str).tolist()
    print(f"{len(d)} hateful tweets: " + ", ".join(f"{c} {int((gold == c).sum())}" for c in LABELS[:7]))

    preds = {}
    # Target model: only the six mapped groups compete. At the operating point a group must pass its own threshold
    # and a tweet may name nothing; the forced choice takes the top mapped group.
    probs = predict_loaded(texts, *ours, args.batch_size)
    idx = [GROUPS.index(g) for g in OURS_TO_CAT]
    p6 = probs[:, idx]
    ours_thr = load_thresholds(args.ours)
    thr = np.array([ours_thr[g] for g in OURS_TO_CAT])
    cat6 = np.array(list(OURS_TO_CAT.values()))
    passing = np.where(p6 >= thr, p6, -1.0)
    preds[("stage 2 (xlmr_target)", "operating point, may name nothing")] = np.where(
        passing.max(axis=1) >= 0, cat6[passing.argmax(axis=1)], "<none>")
    preds[("stage 2 (xlmr_target)", "forced choice among the five categories")] = cat6[p6.argmax(axis=1)]

    # cardiffnlp: its decision is the argmax over the eight labels, `not_hate` included (a miss on these tweets); the
    # forced choice restricts it to the five mapped categories.
    pc = predict_loaded(texts, *cardiff, args.batch_size, output="softmax")
    preds[(args.cardiff, "operating point, may name nothing")] = np.array(LABELS)[pc.argmax(axis=1)]
    ci = [LABELS.index(c) for c in CATS]
    preds[(args.cardiff, "forced choice among the five categories")] = np.array(CATS)[pc[:, ci].argmax(axis=1)]

    rows = []
    for (model, mode), pred in preds.items():
        row = {"split": split, "model": model, "mode": mode, "tweets": len(d)}
        for c in CATS:
            row[f"f1_{c}"] = f1(gold == c, pred == c)
            row[f"n_{c}"] = int((gold == c).sum())
        row["macro_f1_five"] = float(np.mean([row[f"f1_{c}"] for c in CATS]))
        row["named_nothing_or_other"] = float(np.mean(~np.isin(pred, CATS)))
        rows.append(row)
    out = pd.DataFrame(rows)
    path = Path(args.out.format(split=split))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print("\n" + out.round(3).T.to_string())
    print(f"\n-> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", default=["validation"], choices=["validation", "test"])
    ap.add_argument("--data", default="resources/supertweeteval/{split}.jsonl")
    ap.add_argument("--ours", default="results/models/xlmr_target")
    ap.add_argument("--cardiff", default="cardiffnlp/twitter-roberta-large-hate-latest")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/stage2_targets/benchmarks/supertweeteval_{split}.csv")
    args = ap.parse_args()
    # Each model is loaded once for every split; the batches of a split are the same as in a run on that split alone.
    ours, cardiff = load_model(args.ours), load_model(args.cardiff)
    for split in args.split:
        score_split(split, args, ours, cardiff)


if __name__ == "__main__":
    main()

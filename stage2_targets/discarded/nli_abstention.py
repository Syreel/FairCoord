"""Test whether the zero-shot NLI target step can abstain on HateXplain posts whose annotators name no group.
Usage: python stage2_targets/discarded/nli_abstention.py --dataset <path>/dataset.json \\
           --divisions <path>/post_id_divisions.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
# The nine group hypotheses of the NLI step.
GROUP_LABELS = ["black people", "gay people", "trans people", "jews", "Muslims",
                "immigrants", "women", "disabled people", "indigenous people"]
NONE_LABEL = "no particular group of people"
# HateXplain target names onto those labels, only where the mapping is unambiguous.
TARGET_MAP = {
    "African": "black people", "Islam": "Muslims", "Women": "women", "Jewish": "jews",
    "Homosexual": "gay people", "Refugee": "immigrants", "Disability": "disabled people",
    "Indigenous": "indigenous people",
}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Compute the ROC AUC from ranks.

    :param score: [np.ndarray] Scores.
    :param y: [np.ndarray] 0/1 truth.
    :return: [float] AUC, NaN when one class is empty.
    """
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def load_split(dataset: str, divisions: str, split: str) -> pd.DataFrame:
    """Read the posts of a HateXplain split with a clean truth: a majority naming a mapped group, or saying None.

    :param dataset: [str] HateXplain dataset.json.
    :param divisions: [str] HateXplain post_id_divisions.json.
    :param split: [str] train, val or test.
    :return: [pd.DataFrame] One row per post: text, has_target (0/1), gold groups.
    """
    data = json.load(open(dataset))
    rows = []
    for pid in json.load(open(divisions))[split]:
        rec = data.get(pid)
        if not rec:
            continue
        counts = collections.Counter(t for a in rec["annotators"]
                                     for t in set(a.get("target", [])))
        named = {t for t, n in counts.items() if n >= 2 and t != "None"}
        none_votes = counts.get("None", 0)
        # A clean negative needs a majority saying None and nobody naming a group; a clean
        # positive needs a majority naming a group that maps onto the taxonomy. Posts that
        # satisfy neither are dropped rather than forced into one side.
        mapped = {TARGET_MAP[t] for t in named if t in TARGET_MAP}
        if none_votes >= 2 and not named:
            rows.append({"text": " ".join(rec["post_tokens"]), "has_target": 0, "gold": None})
        elif mapped:
            rows.append({"text": " ".join(rec["post_tokens"]), "has_target": 1,
                         "gold": sorted(mapped)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--divisions", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="Posts to sample; 0 = the whole split.")
    ap.add_argument("--out", default="results/stage2_targets/discarded/nli_abstention.csv")
    args = ap.parse_args()

    df = load_split(args.dataset, args.divisions, args.split)
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=0).reset_index(drop=True)
    print(f"=== split '{args.split}': {len(df):,} posts with a clean truth ===")
    print(f"    with a human target: {int(df['has_target'].sum()):,} | "
          f"without (the majority says None): {int((1 - df['has_target']).sum()):,}")

    from transformers import pipeline
    clf = pipeline("zero-shot-classification", model=MODEL_NAME, batch_size=args.batch_size)
    labels = GROUP_LABELS + [NONE_LABEL]
    print(f"\n{MODEL_NAME}, multi_label=True, {len(labels)} hypotheses "
          f"(9 groups + '{NONE_LABEL}')")

    scores = []
    texts = df["text"].astype(str).tolist()
    for i, res in enumerate(clf(texts, candidate_labels=labels, multi_label=True)):
        scores.append(dict(zip(res["labels"], res["scores"])))
        if i % 200 == 0:
            print(f"  {i:5d}/{len(texts)}", flush=True)
    sc = pd.DataFrame(scores)
    df = pd.concat([df, sc.add_prefix("nli:")], axis=1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    y = df["has_target"].to_numpy()
    max_group = sc[GROUP_LABELS].max(axis=1).to_numpy()
    none_sc = sc[NONE_LABEL].to_numpy()

    print("\n=== separating 'has a target' from 'has none' ===")
    rows = [
        {"criterion": "threshold · max over the 9 groups", "AUC": auc(max_group, y)},
        {"criterion": "none-label · 1 − score('no group')", "AUC": auc(-none_sc, y)},
        {"criterion": "margin · max(groups) − score(no group)", "AUC": auc(max_group - none_sc, y)},
    ]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n0.5 = no ability to abstain at ANY threshold.")

    print("\n=== score distributions, where the two classes separate or not ===")
    for name, s in [("max over the 9 groups", max_group), ("score 'no group'", none_sc)]:
        a = s[y == 1]
        b = s[y == 0]
        print(f"  {name:24s} with a target {np.median(a):.3f} "
              f"[{np.percentile(a, 25):.3f}–{np.percentile(a, 75):.3f}] | "
              f"without {np.median(b):.3f} [{np.percentile(b, 25):.3f}–{np.percentile(b, 75):.3f}]")

    # Abstention is only worth having if the target it then names is right.
    pos = df[df["has_target"] == 1].copy()
    pred = sc.loc[pos.index, GROUP_LABELS].idxmax(axis=1)
    ok = [p in g for p, g in zip(pred, pos["gold"])]
    print(f"\n=== when there is a target, does NLI pick it? {np.mean(ok)*100:.1f}% "
          f"of {len(pos):,} posts ===")
    per = pd.DataFrame({"gold": pos["gold"].map(lambda g: g[0]), "ok": ok})
    print(per.groupby("gold")["ok"].agg(["size", "mean"]).assign(
        accuracy=lambda x: x["mean"] * 100)[["size", "accuracy"]]
        .sort_values("accuracy", ascending=False).to_string(float_format=lambda x: f"{x:.1f}"))

    print("\nHow to decide: if the abstention AUC exceeds ~0.75 and the accuracy on the target")
    print("holds, NLI is back in play and beats the lexicon, because it also catches implicit")
    print("hate the lexicon cannot see. If it stays near 0.5, the flaw is in the model and not")
    print("in the way it is queried, and the question is closed.")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
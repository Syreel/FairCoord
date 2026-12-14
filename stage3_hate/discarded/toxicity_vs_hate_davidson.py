"""Compare Detoxify and BERT-HateXplain on Davidson, which neither was trained on: hate against the rest and offensive.
Usage: python stage3_hate/discarded/toxicity_vs_hate_davidson.py --davidson <path>/davidson.csv \\
           --out results/stage3_hate/discarded/davidson_headtohead.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HX_MODEL = "Hate-speech-CNERG/bert-base-uncased-hatexplain"
# Davidson's encoding, from the paper and the released file.
CLASSES = {0: "hate speech", 1: "offensive", 2: "neither"}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Compute the ROC AUC from average ranks.

    :param score: [np.ndarray] Scores.
    :param y: [np.ndarray] 0/1 truth.
    :return: [float] AUC, NaN when one class is empty.
    """
    r = pd.Series(score).rank().to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Compute accuracy, precision, recall and F1 of 0/1 predictions.

    :param y: [np.ndarray] 0/1 truth.
    :param pred: [np.ndarray] 0/1 predictions.
    :return: [dict] The four measures.
    """
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / len(y), "precision": pr, "recall": rc,
            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}


def best_threshold(score: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    """Find the threshold of best accuracy on a 0.05 grid, so each model is read at its own operating point.

    :param score: [np.ndarray] Scores.
    :param y: [np.ndarray] 0/1 truth.
    :return: [tuple] Threshold and the measures at it.
    """
    best = (0.0, {"accuracy": 0.0})
    for t in np.arange(0.05, 0.96, 0.05):
        m = metrics(y, (score > t).astype(int))
        if m["accuracy"] > best[1]["accuracy"]:
            best = (float(t), m)
    return best


@torch.no_grad()
def score_hatexplain(texts: list[str], device: str, batch_size: int) -> pd.DataFrame:
    """Score texts with BERT-HateXplain.

    :param texts: [list] Texts to score.
    :param device: [str] Device, cuda or cpu.
    :param batch_size: [int] Texts per batch.
    :return: [pd.DataFrame] One column hx_<class> per class.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HX_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(HX_MODEL).to(device).eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    out = []
    for i in range(0, len(texts), batch_size):
        # Lowercased deliberately: the published tokenizer ships do_lower_case=False on an
        # uncased vocabulary, so any capitalised word would become [UNK].
        chunk = [t.lower() for t in texts[i:i + batch_size]]
        b = tok(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**b).logits, dim=-1).cpu())
        if i % (batch_size * 40) == 0:
            print(f"  hatexplain {i:6d}/{len(texts)}", flush=True)
    p = torch.cat(out).numpy()
    return pd.DataFrame({f"hx_{n.replace(' ', '_')}": p[:, i] for i, n in enumerate(names)})


def score_detoxify(texts: list[str], device: str, batch_size: int, variant: str) -> pd.DataFrame:
    """Score texts with Detoxify.

    :param texts: [list] Texts to score.
    :param device: [str] Device, cuda or cpu.
    :param batch_size: [int] Texts per batch.
    :param variant: [str] Detoxify model, such as multilingual.
    :return: [pd.DataFrame] One column dtx_<head> per head.
    """
    from detoxify import Detoxify
    model = Detoxify(variant, device=device)
    rows = []
    for i in range(0, len(texts), batch_size):
        rows.append(pd.DataFrame(model.predict(texts[i:i + batch_size])))
        if i % (batch_size * 40) == 0:
            print(f"  detoxify   {i:6d}/{len(texts)}", flush=True)
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={c: f"dtx_{c}" for c in out.columns})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--davidson", required=True, help="labeled_data.csv from the repository of the paper.")
    ap.add_argument("--out", default="results/stage3_hate/discarded/davidson_headtohead.csv")
    ap.add_argument("--sample", type=int, default=0, help="Tweets to sample; 0 = all 24,783.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--detoxify-variant", default="multilingual")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = pd.read_csv(args.davidson).dropna(subset=["tweet", "class"])
    if args.sample:
        d = d.sample(min(args.sample, len(d)), random_state=args.seed)
    d = d.reset_index(drop=True)
    texts = d["tweet"].astype(str).tolist()
    print(f"=== Davidson: {len(d):,} tweets, device={args.device} ===")
    print(d["class"].map(CLASSES).value_counts().to_string())

    d = pd.concat([d,
                   score_hatexplain(texts, args.device, args.batch_size),
                   score_detoxify(texts, args.device, args.batch_size, args.detoxify_variant)],
                  axis=1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out, index=False)

    y_hate = (d["class"] == 0).astype(int).to_numpy()
    scores = {
        "HateXplain p(hate)": d["hx_hate_speech"].to_numpy(),
        "HateXplain p(hate)+p(off)": (d["hx_hate_speech"] + d["hx_offensive"]).to_numpy(),
        "Detoxify toxicity": d["dtx_toxicity"].to_numpy(),
        "Detoxify identity_attack": d["dtx_identity_attack"].to_numpy(),
    }

    print("\n=== task 1: HATE against everything else (class 0 vs 1+2) ===")
    print("The trivial baseline 'nothing is hate' has "
          f"{(1 - y_hate.mean())*100:.1f}% accuracy.\n")
    rows = []
    for name, sc in scores.items():
        t, m = best_threshold(sc, y_hate)
        rows.append({"score": name, "AUC": auc(sc, y_hate), "best threshold": t, **m})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nAUC is the measure to read: it does not depend on the threshold, so it compares the")
    print("models without favouring the one better tuned to this corpus.")

    print("\n=== task 2: separating HATE from the MERELY OFFENSIVE (class 0 vs 1) ===")
    sub = d[d["class"].isin([0, 1])]
    y2 = (sub["class"] == 0).astype(int).to_numpy()
    print(f"{len(sub):,} tweets, {y2.sum():,} of them hateful "
          f"({y2.mean()*100:.1f}%). Trivial baseline {(1-y2.mean())*100:.1f}%.\n")
    rows2 = []
    for name, col in [("HateXplain p(hate)", "hx_hate_speech"),
                      ("Detoxify toxicity", "dtx_toxicity"),
                      ("Detoxify identity_attack", "dtx_identity_attack")]:
        sc = sub[col].to_numpy()
        t, m = best_threshold(sc, y2)
        rows2.append({"score": name, "AUC": auc(sc, y2), "best threshold": t, **m})
    print(pd.DataFrame(rows2).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nThis is the task on which Detoxify is structurally at a disadvantage: toxicity")
    print("does not tell an attack on a group from vulgarity. An AUC near 0.5 here is the")
    print("direct measure of the construct validity problem.")

    print(f"\nSaved -> {args.out}")
    print("\nLimit of the benchmark: Davidson's labels carry a known racial bias, so the")
    print("absolute numbers are not a clean estimate; the RELATIVE comparison of the two")
    print("models still holds, with the same labels for both.")


if __name__ == "__main__":
    main()
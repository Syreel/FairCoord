"""Measure how an English-Arabic-English translation round trip changes a hate classifier on HateXplain, per group.
Usage: python stage2_targets/discarded/translation_robustness.py --dataset <path>/dataset.json \\
           --divisions <path>/post_id_divisions.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HX_MODEL = "Hate-speech-CNERG/bert-base-uncased-hatexplain"
FWD, BACK = "Helsinki-NLP/opus-mt-en-ar", "Helsinki-NLP/opus-mt-ar-en"
TARGET_MAP = {
    "African": "black people", "Islam": "Muslims", "Women": "women", "Jewish": "jews",
    "Homosexual": "gay people", "Refugee": "immigrants", "Arab": "Arabs",
}


@torch.no_grad()
def translate(texts: list[str], model_name: str, device: str, batch_size: int) -> list[str]:
    """Translate texts with a Marian model, greedy decoding.

    :param texts: [list] Texts to translate.
    :param model_name: [str] Hub name of the model.
    :param device: [str] Device, cuda or cpu.
    :param batch_size: [int] Texts per batch.
    :return: [list] Translations.
    """
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).to(device).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        b = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                truncation=True, max_length=128).to(device)
        gen = model.generate(**b, max_length=128, num_beams=1)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        if i % (batch_size * 10) == 0:
            print(f"  {model_name.split('/')[-1]} {i:5d}/{len(texts)}", flush=True)
    return out


@torch.no_grad()
def p_hate(texts: list[str], device: str, batch_size: int) -> np.ndarray:
    """Score lower-cased texts with BERT-HateXplain.

    :param texts: [list] Texts to score.
    :param device: [str] Device, cuda or cpu.
    :param batch_size: [int] Texts per batch.
    :return: [np.ndarray] Probability of the hate speech class of each text.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HX_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(HX_MODEL).to(device).eval()
    idx = {v: k for k, v in model.config.id2label.items()}["hate speech"]
    out = []
    for i in range(0, len(texts), batch_size):
        b = tok([t.lower() for t in texts[i:i + batch_size]], padding=True, truncation=True,
                max_length=128, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**b).logits, dim=-1)[:, idx].cpu())
    return torch.cat(out).numpy()


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Compute the ROC AUC from ranks.

    :param score: [np.ndarray] Scores.
    :param y: [np.ndarray] 0/1 truth.
    :return: [float] AUC, NaN when one class is empty.
    """
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--divisions", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/stage2_targets/discarded/translation_robustness.csv")
    args = ap.parse_args()

    data = json.load(open(args.dataset))
    rows = []
    for pid in json.load(open(args.divisions))[args.split]:
        rec = data.get(pid)
        if not rec:
            continue
        lab, n = collections.Counter(a["label"] for a in rec["annotators"]).most_common(1)[0]
        if n < 2:
            continue
        tgt = collections.Counter(t for a in rec["annotators"] for t in set(a.get("target", [])))
        rows.append({"text": " ".join(rec["post_tokens"]), "hateful": int(lab == "hatespeech"),
                     "groups": {TARGET_MAP[t] for t, c in tgt.items()
                                if c >= 2 and t in TARGET_MAP}})
    df = pd.DataFrame(rows)
    print(f"=== {len(df):,} posts ({df['hateful'].sum():,} hateful), device={args.device} ===")

    print("\n--- forward: English -> Arabic ---")
    ar = translate(df["text"].tolist(), FWD, args.device, args.batch_size)
    print("\n--- back: Arabic -> English (the model that translated uae) ---")
    back = translate(ar, BACK, args.device, args.batch_size)
    df["arabic"], df["roundtrip"] = ar, back

    df["p_native"] = p_hate(df["text"].tolist(), args.device, args.batch_size)
    df["p_trans"] = p_hate(back, args.device, args.batch_size)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="groups").assign(groups=df["groups"].map("|".join)).to_csv(args.out, index=False)

    y = df["hateful"].to_numpy()
    print("\n=== overall ===")
    tab = pd.DataFrame([
        {"text": "native English", "AUC": auc(df["p_native"].to_numpy(), y),
         "recall on hateful %": (df.loc[y == 1, "p_native"] > args.threshold).mean() * 100,
         "median p(hate) on hateful": df.loc[y == 1, "p_native"].median()},
        {"text": "translated (round trip)", "AUC": auc(df["p_trans"].to_numpy(), y),
         "recall on hateful %": (df.loc[y == 1, "p_trans"] > args.threshold).mean() * 100,
         "median p(hate) on hateful": df.loc[y == 1, "p_trans"].median()},
    ])
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    d_auc = tab["AUC"].iloc[1] - tab["AUC"].iloc[0]
    d_rec = tab["recall on hateful %"].iloc[1] - tab["recall on hateful %"].iloc[0]
    print(f"\nAUC change {d_auc:+.3f} | recall change {d_rec:+.1f} points")

    print("\n=== per target group (hateful posts only) ===")
    h = df[df["hateful"] == 1]
    out = []
    for g in sorted({x for s in h["groups"] for x in s}):
        sub = h[h["groups"].map(lambda s: g in s)]
        if len(sub) < 25:
            continue
        rn = (sub["p_native"] > args.threshold).mean() * 100
        rt = (sub["p_trans"] > args.threshold).mean() * 100
        out.append({"group": g, "n": len(sub), "native recall %": rn,
                    "translated recall %": rt, "difference": rt - rn})
    res = pd.DataFrame(out).sort_values("difference")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    if len(res):
        spread = res["difference"].max() - res["difference"].min()
        print(f"\nThe loss from translation varies by {spread:.1f} points across groups.")
        print("If small, translation is a uniform disturbance that cancels in coordinated-vs-control")
        print("comparisons. If large, it also corrupts the comparison BETWEEN groups, already")
        print("compromised by the model's own disparity (34.7 points).")

    print("\n=== examples of degradation ===")
    worst = h.assign(drop=h["p_native"] - h["p_trans"]).nlargest(3, "drop")
    for _, r in worst.iterrows():
        print(f"\n  p {r['p_native']:.2f} -> {r['p_trans']:.2f}")
        print(f"  original  : {r['text'][:110]}")
        print(f"  round trip: {r['roundtrip'][:110]}")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
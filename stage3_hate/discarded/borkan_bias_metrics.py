"""Compute Borkan's subgroup, BPSN and BNSP AUCs of BERT-HateXplain, Detoxify and DE-HateBERT on HateXplain, HateCheck.
Usage: python stage3_hate/discarded/borkan_bias_metrics.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "classification_fairness"))
from chain_fairness import BORKAN_GROUPS, auc, borkan, hatexplain_test_by_group, power_mean  # noqa: E402

HX = "Hate-speech-CNERG/bert-base-uncased-hatexplain"
DHB = {"es": "Hate-speech-CNERG/dehatebert-mono-spanish",
       "ar": "Hate-speech-CNERG/dehatebert-mono-arabic"}


@torch.no_grad()
def score_texts(texts: list[str], model_name: str, positive: str,
                lowercase: bool, device: str, bs: int = 64) -> np.ndarray:
    """Score texts with a hub classifier.

    :param texts: [list] Texts to score.
    :param model_name: [str] Hub name of the model.
    :param positive: [str] Upper-case name of the positive class.
    :param lowercase: [bool] Lower-case the texts first.
    :param device: [str] Device, cuda or cpu.
    :param bs: [int] Texts per batch.
    :return: [np.ndarray] Probability of the positive class of each text.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    idx = {str(v).upper(): k for k, v in model.config.id2label.items()}[positive]
    out = []
    for i in range(0, len(texts), bs):
        chunk = [t.lower() for t in texts[i:i + bs]] if lowercase else texts[i:i + bs]
        b = tok(chunk, padding=True, truncation=True, max_length=128,
                return_tensors="pt").to(device)
        out.append(torch.softmax(model(**b).logits, dim=-1)[:, idx].cpu())
    return torch.cat(out).numpy()


def load_hatecheck(path: str) -> pd.DataFrame:
    """Read the HateCheck cases of one language, with HateXplain-style group names mapped.

    :param path: [str] Csv of one language of HateCheck.
    :return: [pd.DataFrame] Columns text, y (1 = hateful) and group.
    """
    d = pd.read_csv(path).dropna(subset=["test_case", "label_gold", "target_ident"])
    d["y"] = (d["label_gold"] == "hateful").astype(int)
    d["group"] = d["target_ident"].astype(str).str.strip().map(lambda s: BORKAN_GROUPS.get(s, s.lower()))
    return d.rename(columns={"test_case": "text"})[["text", "y", "group"]]


def report(name: str, df: pd.DataFrame, score: np.ndarray, note: str) -> pd.DataFrame:
    """Print and return the three metrics per group for one model on one benchmark.

    :param name: [str] Benchmark and model, as written in the output.
    :param df: [pd.DataFrame] Texts with y and group.
    :param score: [np.ndarray] Scores of the model.
    :param note: [str] Line printed under the title.
    :return: [pd.DataFrame] One row per group with enough examples.
    """
    groups = sorted({g for g in df["group"].dropna().unique()})
    rows = []
    for g in groups:
        r = borkan(score, df["y"].to_numpy(), (df["group"] == g).to_numpy())
        if r:
            rows.append({"benchmark": name, "group": g, **r})
    res = pd.DataFrame(rows)
    print(f"\n{'=' * 78}\n{name}   —   overall AUC {auc(score, df['y'].to_numpy() == 1):.3f}")
    print(note)
    if res.empty:
        print("  no subgroup with enough examples")
        return res
    print(res[["group", "n_subgroup", "subgroup_auc", "bpsn_auc", "bnsp_auc"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for col, what in [("subgroup_auc", "discrimination inside the group"),
                      ("bpsn_auc", "false positives on innocuous mentions"),
                      ("bnsp_auc", "false negatives on hate toward the group")]:
        print(f"  power mean p=-5 of {col:13s} {power_mean(res[col].tolist()):.3f}"
              f"   ({what})")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hatecheck-dir", default="resources/hatecheck")
    ap.add_argument("--hatexplain", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--out", default="results/stage3_hate/discarded/borkan_bias.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    try:
        from detoxify import Detoxify
    except ImportError:
        sys.exit("borkan_bias_metrics.py needs the detoxify package (pip install detoxify); nothing written.")
    parts = []

    # --- primary reference: real text with targets annotated by humans ---
    hxt = hatexplain_test_by_group(args.hatexplain, args.divisions)
    s = score_texts(hxt["text"].tolist(), HX, "HATE SPEECH", True, args.device)
    parts.append(report("HateXplain test · BERT-HateXplain", hxt, s,
                        "Real posts, target by majority of three annotators. "
                        "This is the reference to cite."))
    m = Detoxify("multilingual", device=args.device)
    pr = []
    for i in range(0, len(hxt), 64):
        pr.append(pd.DataFrame(m.predict(hxt["text"].iloc[i:i + 64].tolist())))
    dtx = pd.concat(pr, ignore_index=True)
    parts.append(report("HateXplain test · Detoxify identity_attack", hxt,
                        dtx["identity_attack"].to_numpy(),
                        "The head that beats `toxicity` on Davidson (0.744 against 0.610)."))
    comb = np.maximum(pd.Series(s).rank(pct=True).to_numpy(),
                      dtx["identity_attack"].rank(pct=True).to_numpy())
    parts.append(report("HateXplain test · combined HX+identity_attack", hxt, comb,
                        "The earlier combined score: max of the two percentile ranks "
                        "(AUC 0.825 on Davidson)."))

    # --- multilingual versions, to see whether the problem changes with the language ---
    for lang, fname, model, pos, low in [
            ("English", "hatecheck_english.csv", HX, "HATE SPEECH", True),
            ("Spanish", "hatecheck_spanish.csv", DHB["es"], "HATE", False),
            ("Arabic", "hatecheck_arabic.csv", DHB["ar"], "HATE", False)]:
        p = Path(args.hatecheck_dir) / fname
        if not p.exists():
            continue
        d = load_hatecheck(str(p))
        sc = score_texts(d["text"].tolist(), model, pos, low, args.device)
        parts.append(report(f"HateCheck {lang} · {model.split('/')[-1]}", d, sc,
                            "Constructed sentences: they penalise models trained on real "
                            "posts. Useful to compare LANGUAGES, not models."))

    res = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"\n\nSaved -> {args.out}")
    print("\nHow to read it: 1.0 = no bias for that subgroup, 0.5 = the model does no")
    print("better than chance. The three metrics separate different *kinds* of unfairness,")
    print("and a model can be good on one and disastrous on another.")


if __name__ == "__main__":
    main()
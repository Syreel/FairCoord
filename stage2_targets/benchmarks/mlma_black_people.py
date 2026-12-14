"""Measure the stage-2 recall of `black people` on MLMA by the word the post uses for the group.
Usage: python stage2_targets/benchmarks/mlma_black_people.py   (results/stage2_targets/benchmarks/mlma_black_people.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage3_hate/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from finetune_xlmr_hate import ar_mlma_class  # noqa: E402
from target_model import GROUPS, MODEL_BY_LANG, load_thresholds, predict  # noqa: E402

# Word families, matched on lowercased text. A post can match more than one.
TERMS = {
    "fr": {"renoi(s), verlan of noirs": r"\brenois?\b", "noir(s), noire(s)": r"\bnoire?s?\b",
           "nègre, negro": r"\bn[eè]gr", "Afrique, africain": r"afri"},
    "ar": {"Africans / Africa (افارقة, افريقيا)": r"[اأإ]فار?ي?ق", "black (سود, اسود)": r"سود"}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlma-fr", default="resources/hatexplain/fr_mlma.csv")
    ap.add_argument("--mlma-ar", default="resources/hatexplain/ar_mlma.csv")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/stage2_targets/benchmarks/mlma_black_people.csv")
    args = ap.parse_args()

    rows = []
    for lang, path in (("fr", args.mlma_fr), ("ar", args.mlma_ar)):
        model = f"results/models/{MODEL_BY_LANG[lang]}"
        d = pd.read_csv(path)
        d = d[[ar_mlma_class(v) is not None for v in d["sentiment"]]]
        d = d[d["group"] == "african_descent"].reset_index(drop=True)
        p = predict(d["tweet"].astype(str).tolist(), model, args.batch_size)
        thr = load_thresholds(model)
        black = p[:, GROUPS.index("black people")] >= thr["black people"]
        imm = p[:, GROUPS.index("immigrants")] >= thr["immigrants"]
        low = d["tweet"].astype(str).str.lower()
        words = {name: low.str.contains(rx, regex=True).to_numpy() for name, rx in TERMS[lang].items()}
        masks = {"all african_descent posts": np.ones(len(d), bool), **words,
                 "none of these words": ~np.any(list(words.values()), axis=0)}
        for name, m in masks.items():
            rows.append({"language": lang, "words": name, "posts": int(m.sum()), "share_of_posts": m.mean(),
                         "recognised_black_people": black[m].mean() if m.any() else np.nan,
                         "assigned_immigrants": imm[m].mean() if m.any() else np.nan})
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False) + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

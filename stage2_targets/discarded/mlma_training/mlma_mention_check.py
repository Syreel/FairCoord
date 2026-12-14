"""Compare the share of posts with a Multilingual HateCheck term of the group, selected by both target models or one.
Usage: python stage2_targets/discarded/mlma_training/mlma_mention_check.py [--new-suffix pos]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from target_model import GROUPS, mhc_terms, predict  # noqa: E402

MHC = {"fr": "resources/hatecheck/hatecheck_french.csv", "ar": "resources/hatecheck/hatecheck_arabic.csv"}
CASES = [("iran1", "fr"), ("uae", "ar"), ("iran1", "ar")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new-suffix", default="pos")
    ap.add_argument("--sample", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stage2_targets/discarded/mlma_mention_check.csv")
    args = ap.parse_args()

    rows = []
    for corpus, lang in CASES:
        terms = mhc_terms(MHC[lang])
        targets = pd.read_csv(f"results/stage2_targets/{corpus}_full.csv", usecols=["id", "language", "groups"])
        targets = targets[targets["language"] == lang]
        posts = pd.read_csv(f"datasets/{corpus}_full_posts.csv", usecols=["id", "text"])
        part = targets.sample(min(args.sample, len(targets)), random_state=args.seed).merge(posts, on="id")
        model = f"results/models/xlmr_target_{lang}_mlma{args.new_suffix}"
        thr = np.array([json.load(open(f"{model}/thresholds.json"))[g] for g in GROUPS])
        new = 1 / (1 + np.exp(-predict(part["text"].astype(str).tolist(), model, 128, output="logits"))) >= thr
        text = part["text"].astype(str).str.lower()
        old_groups = part["groups"].fillna("").astype(str).str.split("|")
        for g in GROUPS:
            if g.lower() not in terms:
                continue
            pat = "|".join(sorted((re.escape(t) for t in terms[g.lower()]), key=len, reverse=True))
            named = text.str.contains(pat, regex=True).to_numpy()
            old = old_groups.apply(lambda x: g in x).to_numpy()
            nw = new[:, GROUPS.index(g)]
            for subset, m in (("both models", old & nw), ("only current", old & ~nw), ("only new", ~old & nw)):
                rows.append({"corpus": corpus, "language": lang, "group": g, "subset": subset,
                             "posts": int(m.sum()), "with_mhc_term": float(named[m].mean()) if m.any() else np.nan,
                             "terms": len(terms[g.lower()])})
        print(f"{corpus} {lang}: done ({len(part)} posts)")
    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(t.pivot_table(index=["corpus", "language", "group"], columns="subset",
                        values=["posts", "with_mhc_term"]).round(3).to_string() + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

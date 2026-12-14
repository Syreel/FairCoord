"""Compare the share of French and Arabic posts the MLMA-trained target models select with the current models'.
Usage: python stage2_targets/discarded/mlma_training/mlma_selection_check.py [--suffix pos]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from target_model import GROUPS, REPORTABLE, predict  # noqa: E402

CORPORA = ["venezuela1", "uae", "ecuador", "iran1"]
# Candidate models; --suffix is appended to the folder name.
NEW = {"fr": "results/models/xlmr_target_fr_mlma", "ar": "results/models/xlmr_target_ar_mlma"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stage2_targets/discarded/mlma_selection_check.csv")
    ap.add_argument("--suffix", default="", help="Model variant, e.g. pos for xlmr_target_fr_mlmapos.")
    args = ap.parse_args()
    new = {k: v + args.suffix for k, v in NEW.items()}

    rows = []
    for corpus in CORPORA:
        targets = pd.read_csv(f"results/stage2_targets/{corpus}_full.csv",
                              usecols=lambda c: c in {"id", "language", "groups"} or c.startswith("p_"))
        targets = targets[targets["language"].isin(new)]
        if targets.empty:
            continue
        posts = pd.read_csv(f"datasets/{corpus}_full_posts.csv", usecols=["id", "text"])
        for lang, part in targets.groupby("language"):
            part = part.sample(min(args.sample, len(part)), random_state=args.seed).merge(posts, on="id")
            thr = np.array([json.load(open(f"{new[lang]}/thresholds.json"))[g] for g in GROUPS])
            sel = 1 / (1 + np.exp(-predict(part["text"].astype(str).tolist(), new[lang], 128, output="logits"))) >= thr
            old = part["groups"].fillna("").astype(str).replace({"nan": ""})
            r = {"corpus": corpus, "language": lang, "posts_in_corpus": int((targets["language"] == lang).sum()),
                 "sampled": len(part), "selected_now": (old != "").mean(), "selected_new": sel.any(axis=1).mean(),
                 "reportable_now": old.apply(lambda x: any(g in x.split("|") for g in REPORTABLE)).mean(),
                 "reportable_new": sel[:, [GROUPS.index(g) for g in REPORTABLE]].any(axis=1).mean()}
            for g in REPORTABLE:
                r[f"{g}_now"] = old.str.split("|").apply(lambda x: g in x).mean()
                r[f"{g}_new"] = sel[:, GROUPS.index(g)].mean()
            rows.append(r)
            print(f"{corpus} {lang}: selected {r['selected_now']:.1%} -> {r['selected_new']:.1%}, reportable "
                  f"groups {r['reportable_now']:.1%} -> {r['reportable_new']:.1%} (sample {len(part)})")
    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print("\n" + t.round(4).T.to_string() + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

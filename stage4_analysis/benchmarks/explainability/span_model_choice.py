"""Check which single model's Shapley word attributions agree most with the ensemble's, on its hate posts (GPU).
Usage: python stage4_analysis/benchmarks/explainability/span_model_choice.py
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method/explainability"))
from hate_spans import load_hate_posts, normalise  # noqa: E402
from span_attribution import HateScorer, shapley  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402

TOP = 5            # top words compared per post, as in X-MuTeST's evaluation
MIN_POSTS = 5      # posts a word needs to enter the word-level comparison


def compare(a: list[np.ndarray], b: list[np.ndarray], words: list[list[str]]) -> dict:
    """Measure the agreement of two attributions of the same posts, post by post and on the mean value per word.

    :param a: [list] Attribution of each word of each post, first model.
    :param b: [list] The same, second model.
    :param words: [list] Words of each post.
    :return: [dict] Top-1 and top-k agreement, rank correlation per post and on the word means.
    """
    top1, topk, rho = [], [], []
    for x, y in zip(a, b):
        top1.append(np.argmax(x) == np.argmax(y))
        k = min(TOP, len(x))
        topk.append(len(set(np.argsort(-x)[:k]) & set(np.argsort(-y)[:k])) / k)
        if len(x) >= 3:
            rho.append(spearmanr(x, y)[0])
    # The word lists rank words by their mean value over the posts they occur in.
    rows = [(normalise(w), u, v) for ws, x, y in zip(words, a, b) for w, u, v in zip(ws, x, y)]
    t = pd.DataFrame(rows, columns=["word", "a", "b"]).groupby("word").agg(
        n=("a", "size"), a=("a", "mean"), b=("b", "mean"))
    t = t[t.n >= MIN_POSTS]
    return {"same_top_word": np.mean(top1), f"top{TOP}_overlap": np.mean(topk),
            "spearman_in_post": np.nanmean(rho), "words_compared": len(t),
            "spearman_word_means": spearmanr(t.a, t.b)[0] if len(t) > 2 else np.nan}


def main() -> None:
    """Each candidate (the five members, the single refit model) is compared with the ensemble, next to how much
    two members agree with each other. With the same random orders the members' mean is exactly the ensemble's,
    since the estimator is linear in p_hate."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--posts-dir", default="datasets")
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--members", nargs="+", default=[f"results/models/xlmr_hate_v5cv_fold{k}" for k in range(5)])
    ap.add_argument("--others", nargs="+", default=["results/models/xlmr_hate_v5cv"],
                    help="Candidates outside the ensemble.")
    ap.add_argument("--n", type=int, default=400, help="Hate posts sampled across the corpora.")
    ap.add_argument("--n-perm", type=int, default=20, help="Random orders per post, as in hate_spans.py.")
    ap.add_argument("--max-words", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/stage4_analysis/benchmarks/span_model_choice.csv")
    args = ap.parse_args()

    posts = pd.concat([load_hate_posts(f"{c}_full", args.hate_dir, args.posts_dir).assign(corpus=c)
                       for c in args.corpora])
    posts["words"] = [t.split()[:args.max_words] for t in posts["text"]]
    posts = posts[posts["words"].str.len() > 0].sample(args.n, random_state=args.seed).reset_index(drop=True)
    words = posts["words"].tolist()
    print(f"{len(posts)} hate posts; languages: " + posts["language"].value_counts().to_dict().__repr__())

    sh = {}
    for m in args.members + args.others:
        scorer = HateScorer(m)
        # The same seed for every model: the same random orders, so the members' mean is the ensemble's.
        sh[m], _, _ = shapley(words, scorer, args.n_perm, np.random.default_rng(args.seed))
        del scorer
        torch.cuda.empty_cache()
        print(f"  {m}: done", flush=True)
    ens = [np.mean(v, axis=0) for v in zip(*(sh[m] for m in args.members))]

    rows = [{"candidate": Path(m).name, "against": "ensemble", "in_ensemble": m in args.members,
             **compare(sh[m], ens, words)} for m in args.members + args.others]
    pairs = [compare(sh[a], sh[b], words) for a, b in combinations(args.members, 2)]
    rows.append({"candidate": f"two members (mean of {len(pairs)} pairs)", "against": "each other",
                 "in_ensemble": True,
                 **pd.DataFrame(pairs).mean().to_dict()})
    # Per language, for the closest member: whether one language drives the agreement.
    t = pd.DataFrame(rows)
    best = t[t.in_ensemble & t.against.eq("ensemble")].sort_values(f"top{TOP}_overlap").iloc[-1]["candidate"]
    for lang, idx in posts.groupby("language").groups.items():
        idx = list(idx)
        for m in args.members + args.others:
            if Path(m).name in (best, *(Path(o).name for o in args.others)):
                rows.append({"candidate": Path(m).name, "against": f"ensemble, {lang} ({len(idx)} posts)",
                             "in_ensemble": m in args.members,
                             **compare([sh[m][i] for i in idx], [ens[i] for i in idx], [words[i] for i in idx])})
    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print("\n" + t.round(3).to_string(index=False) + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

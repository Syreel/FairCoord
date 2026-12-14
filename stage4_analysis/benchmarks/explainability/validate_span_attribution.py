"""Compare occlusion, Shapley values and X-MuTeST with the HateXplain rationales and on faithfulness (GPU).
Usage: python stage4_analysis/benchmarks/explainability/validate_span_attribution.py
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method/explainability"))
from span_attribution import (XMUTEST_TOP, HateScorer, Progress, faithfulness,  # noqa: E402
                              ngram_xmutest, ngram_xmutest_code, occlusion, shapley)
from common import test_rng  # noqa: E402

# xmutest = the method as published; xmutest_code = the authors' released notebooks.
METHODS = ("shapley", "occlusion", "xmutest", "xmutest_code", "random")


def load_val(dataset: str, divisions: str) -> pd.DataFrame:
    """Read the val posts whose majority label is hatespeech, with the annotators' rationales. The val split never
    enters the training of the stage-3 models, which use the train split only.

    Only hatespeech: the score explained is p(hatespeech), and offensive rationales justify a
    different label. Rationales are one 0/1 vector per annotator over post_tokens; the soft
    reference is their mean, the hard one the tokens at least half of them selected.
    """
    d = json.load(open(dataset))
    rows = []
    for pid in json.load(open(divisions))["val"]:
        p = d[pid]
        lab, cnt = collections.Counter(a["label"] for a in p["annotators"]).most_common(1)[0]
        if lab != "hatespeech" or cnt < 2 or not p.get("rationales"):
            continue
        r = np.array(p["rationales"], dtype=float)
        if r.shape[1] != len(p["post_tokens"]):
            continue
        soft = r.mean(axis=0)
        rows.append({"post_id": pid, "words": p["post_tokens"], "soft": soft, "hard": soft >= 0.5})
    return pd.DataFrame(rows)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute the area under the precision-recall curve as the mean precision at each true token.

    :param scores: [np.ndarray] Score of each token.
    :param labels: [np.ndarray] Whether each token is in the rationale.
    :return: [float] Average precision, NaN without true tokens.
    """
    if labels.sum() == 0:
        return np.nan
    order = np.argsort(-scores, kind="stable")
    hits = labels[order].astype(float)
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((prec * hits).sum() / hits.sum())


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Find the contiguous [start, end) runs of True: the spans of a token selection.

    :param mask: [np.ndarray] Selected tokens.
    :return: [list] Spans.
    """
    out, start = [], None
    for j, m in enumerate(mask):
        if m and start is None:
            start = j
        elif not m and start is not None:
            out.append((start, j))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def iou_f1(pred: np.ndarray, hard: np.ndarray) -> float:
    """Compute HateXplain's IOU F1: a span counts as matched when its overlap with a span of the other selection,
    over their union, exceeds 0.5; F1 of matched predicted and matched human spans.

    :param pred: [np.ndarray] Selected tokens.
    :param hard: [np.ndarray] Tokens of the hard rationale.
    :return: [float] IOU F1.
    """
    ps, gs = runs(pred), runs(hard)
    if not gs:
        return np.nan
    if not ps:
        return 0.0

    def iou(a, b):
        """Overlap of two spans over their union."""
        return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]))

    prec = np.mean([any(iou(p, g) > 0.5 for g in gs) for p in ps])
    rec = np.mean([any(iou(p, g) > 0.5 for p in ps) for g in gs])
    return 0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))


def plausibility(attr: np.ndarray, hard: np.ndarray, k: int) -> tuple[float, float, float]:
    """Compute token F1 and IOU F1 of the top-k words against the hard rationale, and AUPRC of the scores.

    Every method is asked for the same k, so none gains by selecting more words.

    :param attr: [np.ndarray] Attribution of each word.
    :param hard: [np.ndarray] Tokens of the hard rationale.
    :param k: [int] Words selected.
    :return: [tuple] Token F1, IOU F1 and AUPRC.
    """
    if hard.sum() == 0:
        return np.nan, np.nan, np.nan
    pred = np.zeros(len(attr), dtype=bool)
    pred[np.argsort(-attr, kind="stable")[:min(k, len(attr))]] = True
    tp = (pred & hard).sum()
    f1 = 0.0 if tp == 0 else 2 * tp / (pred.sum() + hard.sum())
    return float(f1), iou_f1(pred, hard), average_precision(attr, hard)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--model-dir", default="results/models/xlmr_hate_v5ens")
    ap.add_argument("--n-perm", type=int, default=20, help="Random orders per post for Shapley.")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=100, help="Posts per scoring call, for progress.")
    ap.add_argument("--limit", type=int, default=None, help="Cap on posts, for a smoke test.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results/stage4_analysis/benchmarks/span_attribution")
    args = ap.parse_args()

    val = load_val(args.dataset, args.divisions)
    if args.limit:
        val = val.head(args.limit)
    posts = val["words"].tolist()
    k_mean = max(1, round(float(np.mean([h.sum() for h in val["hard"]]))))
    print(f"HateXplain val, majority hatespeech with rationales: {len(val):,} posts, "
          f"{sum(map(len, posts)):,} words, mean hard rationale {k_mean} words")

    scorer = HateScorer(args.model_dir, args.batch_size)
    rng_shapley, rng_random = test_rng(args.seed, "shapley"), test_rng(args.seed, "random_words")
    attrs = {m: [] for m in METHODS}
    full = np.zeros(len(posts))
    gap = []
    prog = Progress(len(posts), "attribution")
    for s in range(0, len(posts), args.chunk):
        chunk = posts[s:s + args.chunk]
        occ, f = occlusion(chunk, scorer)
        sh, f_sh, e_sh = shapley(chunk, scorer, args.n_perm, rng_shapley)
        xm, _ = ngram_xmutest(chunk, scorer)
        xc, _ = ngram_xmutest_code(chunk, scorer)
        attrs["occlusion"] += occ
        attrs["shapley"] += sh
        attrs["xmutest"] += xm
        attrs["xmutest_code"] += xc
        attrs["random"] += [rng_random.random(len(w)) for w in chunk]
        full[s:s + len(chunk)] = f
        # Efficiency: Shapley values must add up to p(full) - p(empty), or the loop is wrong.
        gap += [abs(a.sum() - (fs - es)) for a, fs, es in zip(sh, f_sh, e_sh)]
        prog.step(len(chunk), scorer.calls)
    print(f"Shapley efficiency check: max |sum - (p_full - p_empty)| = {max(gap):.2e}")

    rows = []
    # eraser: k = mean human rationale length, words deleted, AOPC over five bins.
    # xmutest: k = 5, words replaced by <mask>, as in X-MuTeST's evaluation.
    for protocol, k in (("eraser", k_mean), ("xmutest", XMUTEST_TOP)):
        for method in METHODS:
            a = attrs[method]
            pl = np.array([plausibility(x, h, k) for x, h in zip(a, val["hard"])])
            fa = faithfulness(posts, a, full, scorer, protocol)
            rows.append({"protocol": protocol, "method": method, "posts": "all", "n": len(posts),
                         "token_f1": np.nanmean(pl[:, 0]), "iou_f1": np.nanmean(pl[:, 1]),
                         "auprc": np.nanmean(pl[:, 2]),
                         "comprehensiveness": fa["comprehensiveness"].mean(),
                         "sufficiency": fa["sufficiency"].mean()})
    res = pd.DataFrame(rows)
    print("\n" + res.round(3).to_string(index=False))

    # How often each method agrees with Shapley on the post's single most important word.
    for method in ("occlusion", "xmutest", "xmutest_code"):
        same = np.mean([np.argmax(o) == np.argmax(s) for o, s in zip(attrs[method], attrs["shapley"])])
        print(f"{method} and Shapley pick the same top word in {same:.1%} of posts")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    res.to_csv(out / f"hatexplain_val_metrics{suffix}.csv", index=False)
    long = [{"post_id": pid, "pos": j, "word": w[j], "human": float(soft[j]),
             **{m: float(attrs[m][i][j]) for m in ("shapley", "occlusion", "xmutest", "xmutest_code")}}
            for i, (pid, w, soft) in enumerate(zip(val["post_id"], posts, val["soft"]))
            for j in range(len(w))]
    pd.DataFrame(long).to_csv(out / f"hatexplain_val_words{suffix}.csv", index=False)
    print(f"-> {out}/hatexplain_val_metrics{suffix}.csv, hatexplain_val_words{suffix}.csv "
          f"({scorer.calls:,} forwards in total)")


if __name__ == "__main__":
    main()

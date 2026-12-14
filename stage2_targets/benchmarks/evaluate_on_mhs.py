"""Score target models on Measuring Hate Speech at one fixed threshold: F1 and AUC per group.
Usage: python stage2_targets/benchmarks/evaluate_on_mhs.py   (results/stage2_targets/benchmarks/mhs_comparison.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from finetune_xlmr_target import per_group_f1  # noqa: E402
from target_model import GROUPS, mhs_comments, predict  # noqa: E402


def build(path: str, min_frac: float):
    """Read Measuring Hate Speech as one row per comment, a group positive when min_frac of its annotators name it.

    :param path: [str] Parquet file of Measuring Hate Speech, one row per annotation.
    :param min_frac: [float] Share of the annotators of a comment that must mark the group.
    :return: [tuple] Texts, and a 0/1 matrix with one column per group in GROUPS.
    """
    per_comment = mhs_comments(path)
    texts = per_comment["text"].astype(str).tolist()
    labels = np.zeros((len(per_comment), len(GROUPS)), dtype=np.float32)
    for j, g in enumerate(GROUPS):
        labels[:, j] = (per_comment[g] >= min_frac).astype(np.float32)
    return texts, labels


def auc(probs, labels, j):
    """Compute the ROC AUC of one group from Mann-Whitney ranks (ties ranked in order, not averaged).

    :param probs: [np.ndarray] Probabilities, one column per group.
    :param labels: [np.ndarray] Labels, one column per group.
    :param j: [int] Column of the group.
    :return: [float] AUC, NaN when a class is empty.
    """
    gold = labels[:, j] >= 0.5
    if gold.sum() == 0 or (~gold).sum() == 0:
        return float("nan")
    order = np.argsort(probs[:, j])
    r = np.empty(len(order), dtype=float)
    r[order] = np.arange(1, len(order) + 1)
    npos, nneg = int(gold.sum()), int((~gold).sum())
    return (r[gold].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["results/models/xlmr_target", "results/models/xlmt_target"])
    ap.add_argument("--mhs", default="resources/measuring_hate_speech/mhs.parquet")
    ap.add_argument("--min-frac", type=float, default=0.5,
                     help="Share of the annotators of a comment that must name the group.")
    ap.add_argument("--threshold", type=float, default=0.5,
                     help="Threshold of every group and model.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/stage2_targets/benchmarks/mhs_comparison.csv")
    args = ap.parse_args()

    texts, labels = build(args.mhs, args.min_frac)
    print(f"{len(texts):,} comments; positives per group at majority vote:")
    for j, g in enumerate(GROUPS):
        print(f"  {g:<20} {int(labels[:, j].sum()):>7,}")

    rows = []
    for md in args.models:
        probs = 1 / (1 + np.exp(-predict(texts, md, args.batch_size, output="logits")))
        rep = pd.DataFrame(per_group_f1(probs, labels, np.full(len(GROUPS), args.threshold)))
        rep["AUC"] = [auc(probs, labels, j) for j in range(len(GROUPS))]
        rep["model"] = Path(md).name
        rows.append(rep)
        print(f"  scored with {Path(md).name}")

    out = pd.concat(rows, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    for m in ["F1", "AUC"]:
        piv = out.pivot(index="group", columns="model", values=m)
        print(f"\n=== {m} ===")
        print(piv.to_string(float_format=lambda x: f"{x:.2f}" if m == "F1" else f"{x:.3f}"))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()

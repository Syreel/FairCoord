"""Compare the tuned English stage-2 thresholds with 0.50 for every group, on HateXplain validation and on MHS.
Usage: python stage2_targets/benchmarks/english_threshold_check.py   (results/stage2_targets/benchmarks/english_threshold_check.csv)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "classification_fairness"))
sys.path.insert(0, str(ROOT / "stage2_targets/method"))
from chain_fairness import load_mhs  # noqa: E402
from finetune_xlmr_target import build_labels  # noqa: E402
from target_model import GROUPS, REPORTABLE, load_thresholds, predict  # noqa: E402


def hatexplain_val(dataset: str, divisions: str) -> tuple[list[str], pd.DataFrame]:
    """Read the validation split of HateXplain with the target labels of the training (majority of annotators).

    :param dataset: [str] HateXplain dataset file.
    :param divisions: [str] HateXplain split file.
    :return: [tuple] Texts, and a boolean frame with one column per group.
    """
    texts, labels = build_labels(json.load(open(dataset)), json.load(open(divisions))["val"], 2)
    return texts, pd.DataFrame(labels >= 0.5, columns=GROUPS)


def rates(p: np.ndarray, truth: pd.DataFrame, thr: dict) -> list[dict]:
    """Compute recall, false alarms, precision and F1 of each reportable group with at least ten positives.

    :param p: [np.ndarray] Probabilities, one column per group.
    :param truth: [pd.DataFrame] Boolean labels, one column per group.
    :param thr: [dict] Threshold of each group.
    :return: [list] One dict per group.
    """
    rows = []
    for g in REPORTABLE:
        if g not in truth or truth[g].sum() < 10:
            continue
        y, pred = truth[g].to_numpy(), p[:, GROUPS.index(g)] >= thr[g]
        tp, fp = (pred & y).sum(), (pred & ~y).sum()
        rows.append({"group": g, "positives": int(y.sum()), "recall": tp / y.sum(),
                     "false_alarms": fp / (~y).sum(), "precision": tp / max(tp + fp, 1),
                     "f1": 2 * tp / max(2 * tp + fp + (y.sum() - tp), 1)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-model", default="results/models/xlmr_target")
    ap.add_argument("--hatexplain", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--mhs", default="resources/measuring_hate_speech/mhs.parquet")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default="results/stage2_targets/benchmarks/english_threshold_check.csv")
    args = ap.parse_args()

    tuned = {g: float(v) for g, v in load_thresholds(args.target_model).items()}
    rules = {"tuned on val (in use)": tuned, "0.50 for every group": {g: 0.5 for g in GROUPS}}

    rows = []
    mhs = load_mhs(args.mhs)
    val_texts, val_truth = hatexplain_val(args.hatexplain, args.divisions)
    for bench, texts, truth in (("HateXplain val (tuning split)", val_texts, val_truth),
                                ("Measuring Hate Speech", mhs[2], mhs[3])):
        p = predict(texts, args.target_model, args.batch_size)
        for rule, thr in rules.items():
            for r in rates(p, truth, thr):
                rows.append({"benchmark": bench, "rule": rule, "threshold": thr[r["group"]], **r})
    bench_out = pd.DataFrame(rows)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    bench_out.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    print("\n" + bench_out.round(3).to_string(index=False) + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

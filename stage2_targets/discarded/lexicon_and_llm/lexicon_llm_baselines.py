"""Compute the per-group F1 of the two stage-2 baselines: the filtered lexicon on HateXplain test, the LLM on val.
Usage: python stage2_targets/discarded/lexicon_and_llm/lexicon_llm_baselines.py
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from hatexplain_targets import evaluate_lexicon, load_split_tokens  # noqa: E402

GROUPS = ["jews", "gay people", "Muslims", "black people", "immigrants", "women"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--lexicon", default="stage2_targets/lexicon/lexicon_v2_filtered.csv")
    ap.add_argument("--llm", default="results/stage2_targets/discarded/llm_target_span_val_v2.csv")
    ap.add_argument("--out", default="results/stage2_targets/discarded/baselines.csv")
    args = ap.parse_args()

    rows = []
    te = load_split_tokens(args.dataset, args.divisions, "test", 2)
    lex = pd.read_csv(args.lexicon)
    lex = {g: set(s["term"].astype(str).str.lower()) for g, s in lex.groupby("group")}
    r = evaluate_lexicon(te, lex).set_index("group")
    for g in GROUPS:
        rows.append({"baseline": "derived lexicon (filtered)", "split": "test", "group": g,
                     "f1": float(r.loc[g, "F1"])})

    d = pd.read_csv(args.llm)
    human = d["human_groups"].map(ast.literal_eval)
    pred = d["pred_groups"].fillna("[]").map(ast.literal_eval)
    for g in GROUPS:
        y, q = human.map(lambda s: g in s), pred.map(lambda s: g in s)
        tp = int((y & q).sum())
        rows.append({"baseline": "Qwen2.5-7B zero-shot", "split": "val", "group": g,
                     "f1": 200 * tp / (int(y.sum()) + int(q.sum()))})

    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    print(t.pivot(index="group", columns="baseline", values="f1").round(1).to_string())
    print("\nmean over the six groups:\n" + t.groupby(["baseline", "split"])["f1"].mean().round(1).to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

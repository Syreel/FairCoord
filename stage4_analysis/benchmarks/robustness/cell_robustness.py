"""Check that each coordinated-vs-control difference of target_distribution keeps its sign under stricter counts.
Usage: python stage4_analysis/benchmarks/robustness/cell_robustness.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from target_model import REPORTABLE  # noqa: E402


def shares(d: pd.DataFrame) -> pd.Series:
    """Compute the coordinated minus control share (percentage points) of the attacks on each group.

    :param d: [pd.DataFrame] Attacks with their groups and side.
    :return: [pd.Series] Difference per reportable group.
    """
    e = d.assign(g=d["groups"].str.split("|")).explode("g")
    e = e[e["g"].isin(REPORTABLE)]
    s = {side: g["g"].value_counts(normalize=True).reindex(REPORTABLE, fill_value=0) * 100
         for side, g in e.groupby(e["isControl"].astype(bool))}
    return s[False] - s[True]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--analysis-dir", default="results/stage4_analysis", help="Folder of the stage-4 results.")
    ap.add_argument("--posts-dir", default="datasets")
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--min-members", type=int, default=4,
                    help="Members of the five of the stage-3 ensemble that must flag the post.")
    ap.add_argument("--out", default="results/stage4_analysis/benchmarks/cell_robustness.csv")
    args = ap.parse_args()

    # Three counts per group: as reported, only the posts flagged by --min-members members, and each distinct
    # text once (URLs removed).
    rows = []
    for c in args.corpora:
        d = pd.read_csv(f"{args.hate_dir}/{c}_full.csv", usecols=["id", "isControl", "groups", "is_hate", "n_models_hate"])
        d = d[d["groups"].fillna("").str.len() > 0]
        t = pd.read_csv(f"{args.posts_dir}/{c}_full_posts.csv", usecols=["id", "text"])
        d = d.merge(t, on="id", how="left")
        d["norm"] = d["text"].fillna("").str.replace(r"https?://\S+", "", regex=True).str.strip().str.lower()
        hate = d[d["is_hate"].eq(True)]
        reported, strict = shares(hate), shares(d[d["n_models_hate"].ge(args.min_members)])
        distinct = shares(hate.drop_duplicates(["isControl", "norm"]))
        q = pd.read_csv(f"{args.analysis_dir}/fairness/csv/{c}_full_target_distribution.csv").set_index("target")["q_fdr"]
        for g in REPORTABLE:
            rows.append({"operation": c, "group": g, "diff_pp": reported[g], "q_fdr": q.get(g, np.nan),
                         f"diff_pp_{args.min_members}of5": strict[g], "diff_pp_distinct_texts": distinct[g]})
    r = pd.DataFrame(rows)
    r["same_sign"] = ((np.sign(r["diff_pp"]) == np.sign(r[f"diff_pp_{args.min_members}of5"]))
                      & (np.sign(r["diff_pp"]) == np.sign(r["diff_pp_distinct_texts"])))
    r.to_csv(args.out, index=False)
    sig = r["q_fdr"] < 0.05
    print(r.round(2).to_string(index=False))
    print(f"significant cells keeping the sign: {int((sig & r.same_sign).sum())} of {int(sig.sum())}; "
          f"cells changing sign: {int((~r.same_sign).sum())}, of which significant {int((sig & ~r.same_sign).sum())}"
          f"\n-> {args.out}")


if __name__ == "__main__":
    main()

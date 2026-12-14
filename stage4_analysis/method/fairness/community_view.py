"""Tabulate each community's identity posts by group and its hate rate per group, the control as a pseudo-community.
Usage: python stage4_analysis/method/fairness/community_view.py --input results/stage3_hate/ecuador_full.csv \
           --out-prefix results/stage4_analysis/ecuador_full
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import EXCLUDED, drop_low_coverage  # noqa: E402


CONTROL = "control"


def add_hostility(df: pd.DataFrame) -> pd.DataFrame:
    """Add the hostility of each post, the percentile rank of p_hate over the corpus: comparable between communities,
    not between corpora.

    :param df: [pd.DataFrame] Posts of a corpus with p_hate.
    :return: [pd.DataFrame] The same frame with the column hostility.
    """
    df["hostility"] = df["p_hate"].rank(pct=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output of the corpus.")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--min-accounts", type=int, default=10,
                    help="Accounts with 1+ post on the group before a cell is reported.")
    ap.add_argument("--min-posts-account", type=int, default=3)
    ap.add_argument("--min-cells", type=int, default=3,
                    help="Reportable cells a community needs before its row is reported.")
    ap.add_argument("--exclude-groups", nargs="*", default=list(EXCLUDED))
    ap.add_argument("--timeline", default=None,
                    help="Corpus CSV with every post. Defaults to datasets/<corpus>_posts.csv. "
                         "Used only to measure how much of each community the pipeline reads.")
    ap.add_argument("--min-coverage", type=float, default=50.0,
                    help="Drop coordinated communities read below this share of their posts.")
    args = ap.parse_args()

    d = add_hostility(drop_low_coverage(
        pd.read_csv(args.input),
        args.timeline or f"datasets/{Path(args.input).stem}_posts.csv",
        args.min_coverage))
    d["isControl"] = d["isControl"].astype(bool)
    d["groups"] = d["groups"].astype(str)
    coord = d[~d["isControl"]].dropna(subset=["community"]).copy()
    coord["community"] = coord["community"].map(lambda c: f"c{int(float(c))}")
    ctrl = d[d["isControl"]]
    # Unselected posts carry the string "nan" after astype(str): not a group.
    skip = set(args.exclude_groups) | {"nan", "None", ""}
    groups = sorted({g for s in d["groups"] for g in s.split("|")
                     if g and g not in skip})
    base = Path(args.out_prefix)
    # Outputs go to fairness/; --out-prefix names only the corpus.
    csv_dir = base.parent / "fairness" / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_p = str(csv_dir / base.name)

    # The control enters as one pseudo-community, as a reference for ordinary accounts.
    pool = pd.concat([coord, ctrl.assign(community=CONTROL)], ignore_index=True)
    ex = pool.assign(g=pool["groups"].str.split("|")).explode("g")
    ex = ex[ex["g"].isin(groups)]
    big = [c for c, n in ex.groupby("community")["user"].nunique().items()
           if n >= args.min_accounts or c == CONTROL]
    ex = ex[ex["community"].isin(big)]
    print(f"=== {args.input} ===")
    print(f"    {len(coord):,} coordinated posts | {len(big)} communities with "
          f">= {args.min_accounts} accounts | {len(groups)} groups\n")

    # Composition: what each community talks about.
    cnt = ex.pivot_table(index="community", columns="g", values="id", aggfunc="count",
                         fill_value=0)
    comp = cnt.div(cnt.sum(axis=1), axis=0) * 100
    # Control last, so the coordinated communities stay ordered by volume among themselves.
    comp = comp.reindex(sorted(comp.index, key=lambda c: (c == CONTROL, -cnt.loc[c].sum())))
    print("COMPOSITION: share of each community's identity posts, by group (%)")
    print(comp.round(1).to_string())
    comp.to_csv(f"{csv_p}_composition.csv")

    # Hostility per cell (mean percentile rank per account): its guard decides which hate rates are reported.
    # Hate rates are read by column: groups are not comparable.
    acc = (ex.groupby(["community", "g", "user"])["hostility"]
             .agg(["size", "mean"]).reset_index())
    acc = acc[acc["size"] >= args.min_posts_account]
    cell = acc.pivot_table(index="community", columns="g", values="mean", aggfunc="mean")
    n_acc = acc.pivot_table(index="community", columns="g", values="user", aggfunc="count")
    cell = cell.where(n_acc >= 5).reindex(comp.index)
    # Posts and hateful posts behind each cell.
    ex["hit"] = ex.get("is_hate", pd.Series(False, index=ex.index)) == True
    base = ex.pivot_table(index="community", columns="g", values="id", aggfunc="count")
    hate = ex.pivot_table(index="community", columns="g", values="hit", aggfunc="sum")
    base = base.reindex(index=cell.index, columns=cell.columns)
    hate = hate.reindex(index=cell.index, columns=cell.columns).fillna(0)
    # Drop rows left with too few cells. A blank cell is suppressed, never a zero.
    keep = cell.notna().sum(axis=1) >= args.min_cells
    dropped = sorted(cell.index[~keep])
    cell, base, hate = cell[keep], base[keep], hate[keep]
    print("\nHOSTILITY: mean percentile rank per account (cells with 5+ accounts)")
    print(cell.round(3).to_string(na_rep="  —  "))
    if dropped:
        print(f"    rows left out, under {args.min_cells} reportable cells: "
              + ", ".join(dropped))
    rate = (hate / base * 100).where(cell.notna())
    # Row total on distinct posts: a post naming two groups is one post here and two in the cells.
    posts_once = pool[pool["community"].isin(cell.index)].copy()
    posts_once = posts_once[posts_once["groups"].str.split("|").map(
        lambda gs: any(g in groups for g in gs))]
    posts_once["hit"] = posts_once.get("is_hate", pd.Series(False, index=posts_once.index)) == True
    row = posts_once.groupby("community").agg(n=("id", "size"), h=("hit", "sum")).reindex(cell.index)
    row["rate"] = row["h"] / row["n"] * 100
    print("\nHATE RATE: % of the posts naming the group flagged as hate (same cells)")
    print(rate.round(1).to_string(na_rep="  —  "))
    print("    row totals (distinct posts):\n" + row.round(2).to_string())
    rate.to_csv(f"{csv_p}_hate_rate.csv")
    row.rename(columns={"n": "identity_posts", "h": "hateful_posts", "rate": "hate_pct"}).to_csv(
        f"{csv_p}_hate_rate_totals.csv")
    print(f"\nSaved with prefix {csv_p}_*")


if __name__ == "__main__":
    main()
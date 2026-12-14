"""Write the appendix table of each operation's most-named group: per community, its share, rank, posts and hate rate.
Usage: python plotting/table_mentions_hate.py   (results/tables/appendix/mentions_hate.tex)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402
from common import drop_low_coverage  # noqa: E402

IO = {"venezuela1": r"\venezuela", "uae": r"\uae", "ecuador": r"\ecuador", "iran1": r"\iran"}
GROUP = {"Muslims": r"\muslims", "immigrants": r"\immigrants", "women": r"\women", "jews": r"\jews",
         "black people": r"\blackpeople", "gay people": r"\gaypeople"}   # the six reported groups
CONTROL = "control"


def mentions(hate_csv: Path) -> pd.DataFrame:
    """Read the posts of an operation with one row per post and reported group, as community_view.py builds them.

    :param hate_csv: [Path] Stage-3 file of the operation.
    :return: [pd.DataFrame] One row per post and reported group.
    """
    d = drop_low_coverage(pd.read_csv(hate_csv, usecols=["id", "user", "isControl", "community", "groups",
                                                         "is_hate", "language"], low_memory=False),
                          f"datasets/{hate_csv.stem}_posts.csv", 50.0)
    d = d[d["groups"].notna()]          # after the coverage guard, which reads the languages of every post
    d["isControl"] = d["isControl"].astype(bool)
    coord = d[~d["isControl"]].dropna(subset=["community"]).copy()
    coord["community"] = "c" + coord["community"].astype(float).astype(int).astype(str)
    pool = pd.concat([coord, d[d["isControl"]].assign(community=CONTROL)], ignore_index=True)
    ex = pool.assign(g=pool["groups"].astype(str).str.split("|")).explode("g")
    ex = ex[ex["g"].isin(GROUP)].copy()
    ex["hit"] = ex["is_hate"] == True  # noqa: E712 -- NaN on unselected posts must read False
    return ex


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--csv-dir", default="results/stage4_analysis/fairness/csv")
    ap.add_argument("--out", default="results/tables/appendix/mentions_hate.tex")
    ap.add_argument("--csv-out", default="results/stage4_analysis/fairness/csv/mentions_hate.csv")
    args = ap.parse_args()

    rows = []
    for op in OPERATIONS:
        csv = Path(args.csv_dir)
        # The communities of the hostility and concentration tables.
        units = set(pd.read_csv(csv / f"{op}_full_all_community_vs_control.csv")["community"].astype(str))
        units |= set(pd.read_csv(csv / f"{op}_full_concentration_vs_control.csv")["community"].astype(str))
        # Guard of the between-community test: >= 10 accounts with >= 3 posts on the group.
        guard = pd.read_csv(csv / f"{op}_full_all_between_communities.csv")
        guard = set(zip("c" + guard["community"].astype(str), guard["group"]))
        comp = pd.read_csv(csv / f"{op}_full_composition.csv", index_col=0)

        ex = mentions(Path(args.hate_dir) / f"{op}_full.csv")
        cnt = ex.pivot_table(index="community", columns="g", values="id", aggfunc="count", fill_value=0)
        hate = ex.pivot_table(index="community", columns="g", values="hit", aggfunc="sum", fill_value=0)
        top = cnt.loc[sorted(units)].sum().idxmax()     # most-named group over the analysed communities
        share = cnt.div(cnt.sum(axis=1), axis=0) * 100
        for u in sorted(units, key=lambda c: -share.loc[c, top]) + [CONTROL]:
            # Check: the share is the one of the composition figure.
            assert abs(share.loc[u, top] - comp.loc[u, top]) < 1e-9, (op, u)
            rows.append({"operation": op, "group": top, "community": u,
                         "rank": int(cnt.loc[u].rank(ascending=False, method="min")[top]),
                         "share_of_mentions": share.loc[u, top], "mentions_all_groups": int(cnt.loc[u].sum()),
                         "posts": int(cnt.loc[u, top]), "hateful": int(hate.loc[u, top]),
                         "hate_rate": hate.loc[u, top] / cnt.loc[u, top] * 100,
                         "passes_guard": u == CONTROL or (u, top) in guard})
    t = pd.DataFrame(rows)
    Path(args.csv_out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.csv_out, index=False)
    print(t.round(1).to_string(index=False))

    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize",
             r"\caption[Mentions and hate rate per community]{Mentions and hate rate per community, on the "
             r"group each operation's analysed communities name most. Share of mentions: posts naming the "
             r"group over the mentions of all six groups by the community (a post naming two groups counts "
             r"for both); rank: the group's place among the six. Posts: posts selected by Stage~2 that name "
             r"the group; hateful: those flagged by Stage~3; hate rate = hateful / posts. "
             r"$^\dagger$: under the guard of the between-community comparison (ten accounts with three "
             r"posts on the group).}",
             r"\label{tab:app-mentions-hate}",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"\textbf{IO} & \textbf{community} & \textbf{rank} & \textbf{share of mentions (\%)} & "
             r"\textbf{posts} & \textbf{hateful} & \textbf{hate rate (\%)} \\", r"\midrule"]
    for i, (op, b) in enumerate(t.groupby("operation", sort=False)):
        if i:
            lines.append(r"\midrule")
        for j, r in enumerate(b.itertuples()):
            io = f"{IO[op]}, {GROUP[r.group]}" if j == 0 else ""
            cells = [f"c{r.community[1:]}" + ("" if r.passes_guard else r"$^\dagger$"), str(r.rank),
                     f"{r.share_of_mentions:.1f}", f"{r.posts:,}", f"{r.hateful:,}", f"{r.hate_rate:.1f}"]
            if r.community == CONTROL:
                cells = [rf"\textit{{{c}}}" for c in cells]
            lines.append(" & ".join([io] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"\n-> {args.csv_out}\n-> {args.out}")


if __name__ == "__main__":
    main()

"""Count the coordinated and control accounts and posts of each community, and what falls outside any.
Usage: python stage1_coordination/benchmarks/analysed_communities.py   (results/stage1_coordination/analysed_communities*.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from config import OPERATIONS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--posts", default="datasets/{corpus}_full_posts.csv")
    ap.add_argument("--min-accounts", type=int, default=10,
                    help="Coordinated accounts a community needs to be analysed.")
    ap.add_argument("--out", default="results/stage1_coordination/analysed_communities.csv")
    args = ap.parse_args()

    rows, summary = [], []
    for corpus in args.corpora:
        d = pd.read_csv(args.posts.format(corpus=corpus), usecols=["user", "community", "isControl"],
                        dtype={"isControl": bool})
        d["side"] = d["isControl"].map({False: "coord", True: "ctrl"})
        # Accounts and posts per community and side; an account is counted on each side it has posts on.
        g = d.dropna(subset=["community"]).groupby(["community", "side"])
        acc = g["user"].nunique().unstack(fill_value=0)
        posts = g.size().unstack(fill_value=0)
        t = (acc.reindex(columns=["coord", "ctrl"], fill_value=0).add_suffix("_accounts")
             .join(posts.reindex(columns=["coord", "ctrl"], fill_value=0).add_suffix("_posts")))
        t = t[t["coord_accounts"] > 0].copy()
        t["control_account_share"] = t["ctrl_accounts"] / (t["ctrl_accounts"] + t["coord_accounts"])
        t["control_post_share"] = t["ctrl_posts"] / (t["ctrl_posts"] + t["coord_posts"])
        t["analysed"] = t["coord_accounts"] >= args.min_accounts
        t = t.reset_index()
        t["community"] = "c" + t["community"].astype(int).astype(str)
        t.insert(0, "corpus", corpus)
        rows.append(t)

        a = t[t["analysed"]]
        co, ct = d[~d["isControl"]], d[d["isControl"]]
        summary.append({
            "corpus": corpus,
            "coordinated_accounts": co["user"].nunique(),
            "coordinated_accounts_without_community": co.loc[co["community"].isna(), "user"].nunique(),
            "coordinated_posts_without_community_share": co["community"].isna().mean(),
            "control_accounts": ct["user"].nunique(),
            "control_posts_with_community_share": ct["community"].notna().mean(),
            "analysed_communities": len(a),
            "analysed_pure": int((a["ctrl_accounts"] == 0).sum()),
            "analysed_max_control_account_share": a["control_account_share"].max(),
            "analysed_max_control_post_share": a["control_post_share"].max(),
            "control_accounts_in_analysed": int(a["ctrl_accounts"].sum()),
            "control_posts_in_analysed_share": a["ctrl_posts"].sum() / len(ct),
            # The two validation rules of stage 1, for comparison: majority and 80% coordinated accounts.
            "analysed_majority_coordinated": int((a["control_account_share"] < 0.5).sum()),
            "analysed_80pct_coordinated": int((a["control_account_share"] <= 0.2).sum()),
        })
        s = summary[-1]
        print(f"{corpus}: {len(a)} analysed communities, {s['analysed_pure']} pure; "
              f"max control share {s['analysed_max_control_account_share']:.1%} of accounts, "
              f"{s['analysed_max_control_post_share']:.1%} of posts")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(out, index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n" + s.round(3).to_string(index=False) + f"\n-> {out}")


if __name__ == "__main__":
    main()

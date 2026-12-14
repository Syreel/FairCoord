"""Test, inside each group, whether a community's hostility differs from the control's and from its sister communities'.
Usage: python stage4_analysis/method/fairness/hostility_comparisons.py --input results/stage3_hate/uae_full.csv --out-prefix results/stage4_analysis/uae_full_all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import EXCLUDED, benjamini_hochberg, drop_low_coverage, test_rng  # noqa: E402

# The score compared and the threshold above which an account counts as hostile.
SCORE, SCORE_THRESHOLD = "hostility", 0.5


def add_combined(df: pd.DataFrame) -> pd.DataFrame:
    """Add the hostility of each post, the percentile rank of p_hate inside the corpus: comparable within it, never
    across corpora.

    The raw scale does not transfer between languages, the ranking does. Identical texts share
    the same average rank.

    :param df: [pd.DataFrame] Posts with p_hate.
    :return: [pd.DataFrame] The same frame with the column hostility.
    """
    df["hostility"] = df["p_hate"].rank(pct=True)
    return df

def permutation_diff(a: np.ndarray, b: np.ndarray, n_perm: int,
                     rng: np.random.Generator) -> tuple[float, float]:
    """Test the difference of the two means, two-sided, by shuffling the values between the two sets.

    :param a: [np.ndarray] One value per account of the first set.
    :param b: [np.ndarray] One value per account of the second set.
    :param n_perm: [int] Permutations.
    :param rng: [np.random.Generator] Generator of this test.
    :return: [tuple] Difference of the means and p.
    """
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    n_a = len(a)
    count = 0
    # One value per account, so the shuffle reassigns accounts; +1 keeps p above zero.
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(pool[:n_a].mean() - pool[n_a:].mean()) >= abs(obs):
            count += 1
    return float(obs), (count + 1) / (n_perm + 1)


def account_table(df: pd.DataFrame, group: str, col: str, thr: float,
                  min_posts: int) -> pd.DataFrame:
    """Compute, per account, its mean score and hostile share on the posts naming a group. The unit of every test
    is the account, and groups are never compared with each other.

    With col="hostility", thr=0.5, `share_hostile` is the share above the corpus median rank,
    not the share flagged `is_hate`.

    :param df: [pd.DataFrame] Posts with hostility.
    :param group: [str] Group.
    :param col: [str] Score column.
    :param thr: [float] Score above which a post counts as hostile.
    :param min_posts: [int] Posts on the group an account needs.
    :return: [pd.DataFrame] One row per account.
    """
    sub = df[df["groups"].str.contains(group, regex=False)].copy()
    sub = sub.dropna(subset=[col])
    g = sub.groupby(["user", "isControl", "community"], dropna=False).agg(
        n_posts=(col, "size"), mean_score=(col, "mean"),
        share_hostile=(col, lambda s: (s > thr).mean() * 100)).reset_index()
    return g[g["n_posts"] >= min_posts]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output of the corpus.")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--min-posts", type=int, default=3,
                    help="Posts on the group an account needs before it enters.")
    ap.add_argument("--min-accounts", type=int, default=20,
                    help="Control accounts below which the group is not tested.")
    ap.add_argument("--min-community-accounts", type=int, default=10,
                    help="Accounts a community needs before it is compared.")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--exclude-groups", nargs="*", default=list(EXCLUDED),
                    help="Groups whose label source is too thin to carry a rate.")
    ap.add_argument("--content-type", default=None,
                    help="Restrict to one contentType. The raw comparison on uae read "
                         "'the coordinated are less hostile toward Muslims' (0.963) only "
                         "because the control is 80.7%% retweets: on original posts the "
                         "ratio reverses (1.062).")
    ap.add_argument("--timeline", default=None,
                    help="Corpus CSV with every post. Defaults to datasets/<corpus>_posts.csv. "
                         "Used only to measure how much of each community the pipeline reads.")
    ap.add_argument("--min-coverage", type=float, default=50.0,
                    help="Drop coordinated communities read below this share of their posts.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    df["isControl"] = df["isControl"].astype(bool)
    # Coverage guard, as wherever the community is the unit.
    df = drop_low_coverage(df, args.timeline or f"datasets/{Path(args.input).stem}_posts.csv",
                           args.min_coverage)
    df["groups"] = df["groups"].astype(str)
    df = df[df["groups"].ne("nan") & df["groups"].ne("")]

    if "contentType" in df:
        comp = (df.groupby("isControl")["contentType"].value_counts(normalize=True)
                  .unstack(fill_value=0) * 100)
        print("Composition by contentType (%, row = isControl):")
        print(comp.round(1).to_string(), "\n")
        if args.content_type:
            df = df[df["contentType"] == args.content_type]
            print(f"Restricted to contentType={args.content_type}: {len(df):,} posts\n")

    # The rank must be computed AFTER the filter, or it stays relative to a population
    # that is no longer the one under analysis.
    df = add_combined(df)
    groups = sorted({g for s in df["groups"] for g in s.split("|") if g})
    groups = [g for g in groups if g not in args.exclude_groups]
    rng_control, rng_between = test_rng(args.seed, "community_vs_control"), test_rng(args.seed, "between_communities")
    base = Path(args.out_prefix)
    # Outputs go to fairness/; --out-prefix names only the corpus.
    csv_dir = base.parent / "fairness" / "csv"
    plot_dir = base.parent / "fairness" / "plots"
    for _d in (csv_dir, plot_dir, base.parent / "log"):
        _d.mkdir(parents=True, exist_ok=True)
    csv_p = str(csv_dir / base.name)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)

    print(f"=== {args.input} | {len(df):,} posts | {len(groups)} groups tested ===")
    print(f"    accounts with >= {args.min_posts} posts on the group; group skipped "
          f"under {args.min_accounts} accounts per side\n")

    # ---- each community against the control, inside each group -------------------
    # Per community against the control: a pooled ratio is dominated by the largest community.
    rows = []
    for g in groups:
        t = account_table(df, g, "hostility", 0.5, args.min_posts)
        ctrl = t[t["isControl"]]
        if len(ctrl) < args.min_accounts:
            continue
        ctrl_mean = ctrl["mean_score"].mean()
        coord = t[~t["isControl"]].dropna(subset=["community"])
        for comm, sub in coord.groupby("community"):
            if len(sub) < args.min_community_accounts:
                continue
            obs, p = permutation_diff(sub["mean_score"].to_numpy(),
                                      ctrl["mean_score"].to_numpy(), args.n_perm, rng_control)
            rows.append({"group": g, "community": f"c{int(float(comm))}",
                         "acc_comm": len(sub), "acc_ctrl": len(ctrl),
                         "mean_comm": sub["mean_score"].mean(), "mean_ctrl": ctrl_mean,
                         "ratio": sub["mean_score"].mean() / max(ctrl_mean, 1e-9),
                         "hostile_pct_comm": sub["share_hostile"].mean(),
                         "hostile_pct_ctrl": ctrl["share_hostile"].mean(), "p": p})
    res = pd.DataFrame(rows)
    if res.empty:
        print("No community has enough sample against the control.")
        return
    res["q (BH-FDR)"] = benjamini_hochberg(res["p"].to_numpy())
    res.to_csv(f"{csv_p}_community_vs_control.csv", index=False)

    print("=" * 78)
    print("EACH COMMUNITY AGAINST THE CONTROL, inside each group")
    print("=" * 78)
    for g, sub in res.groupby("group"):
        sub = sub.sort_values("ratio")
        above = int((sub["ratio"] > 1).sum())
        # Summary line weighted by accounts, i.e. the pooled comparison.
        w = np.average(sub["ratio"], weights=sub["acc_comm"])
        sig = int((sub["q (BH-FDR)"] < 0.05).sum())
        print(f"\n--- {g}: {len(sub)} communities | {above} above the control | "
              f"weighted pooled {w:.3f} | {sig} significant at q<0.05")
        print(sub[["community", "acc_comm", "mean_comm", "mean_ctrl", "ratio",
                   "hostile_pct_comm", "q (BH-FDR)"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        if above and above < len(sub):
            print(f"    WARNING: the communities disagree, the pooled {w:.3f} "
                  f"does not describe {min(above, len(sub) - above)} of them")

    # ---- between communities, inside each group ----------------------------------
    print("\n" + "=" * 78)
    print("BETWEEN COMMUNITIES of the same operation, inside each group")
    print("=" * 78)
    col, thr = SCORE, SCORE_THRESHOLD
    crows = []
    for g in groups:
        t = account_table(df, g, col, thr, args.min_posts)
        coord = t[~t["isControl"]].dropna(subset=["community"])
        if coord.empty:
            continue
        per_c = coord.groupby("community").agg(
            acc=("user", "size"), mean=("mean_score", "mean"),
            hostile=("share_hostile", "mean"))
        per_c = per_c[per_c["acc"] >= args.min_community_accounts]
        if len(per_c) < 2:
            continue
        # Does community membership explain hostility more than chance? Permute the
        # community label over accounts and compare the spread of community means.
        obs_spread = per_c["mean"].max() - per_c["mean"].min()
        keep = coord["community"].isin(per_c.index).to_numpy()
        vals = coord["mean_score"].to_numpy()[keep]
        codes, _ = pd.factorize(coord["community"].to_numpy()[keep])
        sizes = np.bincount(codes)
        # Means by bincount: a groupby per shuffle is too slow for n_perm shuffles.
        cnt = 0
        for _ in range(args.n_perm):
            m = np.bincount(rng_between.permutation(codes), weights=vals, minlength=len(sizes)) / sizes
            if m.max() - m.min() >= obs_spread - 1e-12:
                cnt += 1
        p = (cnt + 1) / (args.n_perm + 1)
        for c, r in per_c.iterrows():
            # Mean percentile rank of p_hate, not a probability.
            crows.append({"group": g, "community": f"{c:g}" if isinstance(c, float) else c,
                          "accounts": int(r["acc"]), "mean_hostility": r["mean"],
                          "hostile_pct": r["hostile"], "group_spread": obs_spread, "p": p})
        print(f"\n--- {g} | {len(per_c)} communities | spread {obs_spread:.3f} | p={p:.4f} ---")
        print(per_c.assign(community=[f"{c:g}" if isinstance(c, float) else c
                                      for c in per_c.index])
              .sort_values("mean", ascending=False)
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if crows:
        cdf = pd.DataFrame(crows)
        # One test per group, BH across groups as against the control.
        gp = cdf.groupby("group")["p"].first()
        cdf["q (BH-FDR)"] = cdf["group"].map(dict(zip(gp.index, benjamini_hochberg(gp.to_numpy()))))
        cdf.to_csv(f"{csv_p}_between_communities.csv", index=False)

    print(f"\nSaved -> {csv_p}_community_vs_control.csv and _between_communities.csv")
    print("\nDo NOT compare groups with each other: lexical breadth and per-group classifier")
    print("disparities differ between groups. Only the comparison INSIDE each group is valid.")


if __name__ == "__main__":
    main()
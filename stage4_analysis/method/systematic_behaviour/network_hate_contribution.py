"""Test whether the innermost k-core of each community carries more of its hate than of its posts.
Usage: python stage4_analysis/method/systematic_behaviour/network_hate_contribution.py --dataset uae --pipeline-csv results/stage3_hate/uae_full.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
import assortativity  # noqa: E402
from assortativity import coaction_graph  # noqa: E402
from network_position import account_hate_rate  # noqa: E402
from common import benjamini_hochberg, community_coverage, read_languages, test_rng  # noqa: E402

NEAR_COMPLETE = 0.8   # share of nodes in the innermost k-core above which there is no periphery


def two_sided(null: np.ndarray, obs: float) -> float:
    """Compute the two-sided permutation p as twice the smaller tail, with the +1 that keeps it above zero.

    :param null: [np.ndarray] Statistic under each permutation.
    :param obs: [float] Observed statistic.
    :return: [float] P-value.
    """
    n = len(null)
    return float(min(1.0, 2 * min((np.sum(null >= obs) + 1) / (n + 1), (np.sum(null <= obs) + 1) / (n + 1))))


def volume_strata(n_sel: np.ndarray, k: int = 5) -> np.ndarray:
    """Assign each account to a quintile of its selected-post volume (fewer strata when ties leave fewer edges).

    :param n_sel: [np.ndarray] Selected posts of each account.
    :param k: [int] Strata.
    :return: [np.ndarray] Stratum of each account.
    """
    edges = np.unique(np.quantile(n_sel, np.linspace(0, 1, k + 1)[1:-1]))
    return np.searchsorted(edges, n_sel, side="right")


def contribution(n_sel: np.ndarray, n_hate: np.ndarray, core: np.ndarray, n_perm: int,
                 rng: np.random.Generator, strata: np.ndarray | None = None) -> dict:
    """Compute the share of the community's selected posts and of its hateful posts from the core, and the excess.
    Null: each account keeps its volume and receives another account's hate rate (within `strata` when given), so
    hateful posts = permuted rate x own volume.

    :param n_sel: [np.ndarray] Selected posts of each account.
    :param n_hate: [np.ndarray] Hateful posts of each account.
    :param core: [np.ndarray] Whether each account is in the innermost k-core.
    :param n_perm: [int] Permutations.
    :param rng: [np.random.Generator] Generator of this test.
    :param strata: [np.ndarray | None] Volume stratum of each account, for the stratified null.
    :return: [dict] share_posts_core, share_hate_core, excess (pp) and p.
    """
    rate = n_hate / n_sel
    share_posts = n_sel[core].sum() / n_sel.sum()
    tot = n_hate.sum()
    if tot == 0 or core.all() or not core.any():
        return {"share_posts_core": share_posts, "share_hate_core": np.nan, "excess": np.nan, "p": np.nan}
    share_hate = n_hate[core].sum() / tot
    perm = np.tile(rate, (n_perm, 1))
    if strata is None:
        perm = rng.permuted(perm, axis=1)
    else:
        for s in np.unique(strata):
            m = strata == s
            perm[:, m] = rng.permuted(perm[:, m], axis=1)
    h = perm * n_sel
    null = h[:, core].sum(axis=1) / h.sum(axis=1)
    return {"share_posts_core": share_posts, "share_hate_core": share_hate,
            "excess": (share_hate - share_posts) * 100, "p": two_sided(null, share_hate)}


def communities(dataset: str, pipeline_csv: str, timeline: str, min_accounts: int, min_coverage: float):
    """Yield the communities network_position.py tests: coverage guard and at least min_accounts accounts with at
    least 3 selected posts.

    :param dataset: [str] Operation.
    :param pipeline_csv: [str] Stage-3 output of the operation.
    :param timeline: [str] Corpus file with every post.
    :param min_accounts: [int] Accounts a community needs.
    :param min_coverage: [float] Smallest coverage (%) a community needs.
    :return: [Iterator] (community, accounts, selected posts, hateful posts, innermost k-core mask, share in it).
    """
    G = coaction_graph(dataset)
    rate = account_hate_rate(pipeline_csv, 3)
    tl = pd.read_csv(timeline, usecols=["user", "community", "isControl"])
    tl = tl[~tl["isControl"].astype(bool)].dropna(subset=["community"])
    tl["user"] = tl["user"].astype(str)
    membership = tl.groupby("user")["community"].first()
    coverage = community_coverage(timeline, read_languages(pipeline_csv))
    for com, s in membership.groupby(membership):
        in_graph = [u for u in s.index if u in G]
        tested = [u for u in in_graph if u in rate.index]
        if len(tested) < min_accounts or coverage.get(com, 0.0) < min_coverage:
            continue
        g = G.subgraph(in_graph)
        deg = np.array([g.degree(u) for u in tested], float)
        if len(np.unique(deg)) == 1:
            continue
        cn = nx.core_number(g)
        kmax = max(cn.values())
        share_core = float(np.mean([v == kmax for v in cn.values()]))
        yield (int(com), tested, rate.loc[tested, "identity_posts"].to_numpy(float),
               rate.loc[tested, "hateful_posts"].to_numpy(float), np.array([cn[a] == kmax for a in tested]),
               share_core)


def analyse(args) -> None:
    """Test every community of an operation and save the csv.

    :param args: [argparse.Namespace] Command-line arguments.
    """
    rows = []
    rng, rng_strat = test_rng(args.seed, "core_excess"), test_rng(args.seed, "core_excess_stratified")
    for com, acc, n_sel, n_hate, core, share_core in communities(
            args.dataset, args.pipeline_csv, args.timeline, args.min_accounts, args.min_coverage):
        c = contribution(n_sel, n_hate, core, args.n_perm, rng)
        cs = contribution(n_sel, n_hate, core, args.n_perm, rng_strat, volume_strata(n_sel))
        rows.append({"operation": args.dataset, "community": f"c{com}", "core_definition": "max k-core",
                     "n_core": int(core.sum()), "accounts_min3": len(acc),
                     "share_posts_core": c["share_posts_core"], "share_hate_core": c["share_hate_core"],
                     "excess": c["excess"], "p_excess": c["p"], "p_excess_strat": cs["p"],
                     "share_in_max_core": share_core, "near_complete": share_core > NEAR_COMPLETE})
    out = pd.DataFrame(rows)
    for p_col, q_col in (("p_excess", "q_excess"), ("p_excess_strat", "q_excess_strat")):
        ok = out[p_col].notna()
        out.loc[ok, q_col] = benjamini_hochberg(out.loc[ok, p_col].to_numpy())
    cols = ["operation", "community", "core_definition", "n_core", "accounts_min3", "share_posts_core",
            "share_hate_core", "excess", "p_excess", "q_excess", "p_excess_strat", "q_excess_strat",
            "share_in_max_core", "near_complete"]
    out = out[cols]
    path = Path(args.csv_dir) / f"{args.dataset}_full_network_hate_contribution.csv"
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False) + f"\n-> {path}")


def synthetic(args) -> None:
    """Measure the rejection rates on the real graphs and volumes, with hate drawn under three scenarios.

    :param args: [argparse.Namespace] Command-line arguments.
    """
    rows = []
    rng_data = test_rng(args.seed, "synthetic_hate")
    rng, rng_strat = test_rng(args.seed, "core_excess"), test_rng(args.seed, "core_excess_stratified")
    for com, acc, n_sel, n_hate, core, share_core in communities(
            args.dataset, args.pipeline_csv, args.timeline, args.min_accounts, args.min_coverage):
        base = max(n_hate.sum() / n_sel.sum(), 0.02)
        z = (np.log(n_sel) - np.log(n_sel).mean()) / (np.log(n_sel).std() or 1)
        logit = np.log(base / (1 - base))
        scen = {"(a) independent": np.full(len(acc), base),
                "(b) higher in the k-core": np.where(core, min(2 * base, 0.95), base),
                "(c) volume only": 1 / (1 + np.exp(-(logit - 0.7 * z)))}
        strata = volume_strata(n_sel)
        for name, r in scen.items():
            for _ in range(args.reps):
                # Each account's own rate varies around the scenario (beta, mean r), then binomial.
                ri = rng_data.beta(r * 20, (1 - r) * 20)
                h = rng_data.binomial(n_sel.astype(int), ri).astype(float)
                rows.append({"operation": args.dataset, "community": f"c{com}", "scenario": name,
                             "near_complete": share_core > NEAR_COMPLETE,
                             "p_excess_kcore": contribution(n_sel, h, core, args.n_perm, rng)["p"],
                             "p_excess_strat_kcore": contribution(n_sel, h, core, args.n_perm, rng_strat, strata)["p"]})
    out = pd.DataFrame(rows)
    path = Path(args.synthetic_out.format(dataset=args.dataset))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.groupby("scenario").agg(lambda s: (s < 0.05).mean() if s.dtype == float else len(s))
          .drop(columns=["operation", "community", "near_complete"]).round(3).to_string() + f"\n-> {path}")


def summarise(csv_dir: Path) -> pd.DataFrame:
    """Count, per operation, the communities tested, the nearly complete ones, and those whose k-core carries
    significantly more or less hate than posts (volume-stratified null, the one that holds 5% when hate follows
    volume only).

    :param csv_dir: [Path] Folder of the <operation>_full_network_hate_contribution.csv files.
    :return: [pd.DataFrame] One row per operation.
    """
    rows = []
    for f in sorted(csv_dir.glob("*_full_network_hate_contribution.csv")):
        t = pd.read_csv(f)
        sig = t["q_excess_strat"] < 0.05
        rows.append({"operation": f.name.split("_full_")[0], "communities": len(t),
                     "near_complete": int(t["near_complete"].sum()),
                     "excess_pos_kcore": int((sig & (t["excess"] > 0)).sum()),
                     "excess_neg_kcore": int((sig & (t["excess"] < 0)).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="Required unless --summary.")
    ap.add_argument("--summary", action="store_true",
                    help="Only summarise the existing *_full_network_hate_contribution.csv per operation.")
    ap.add_argument("--pipeline-csv", help="Stage-3 output of the operation.")
    ap.add_argument("--timeline", default=None)
    ap.add_argument("--cg-root", default=None)
    ap.add_argument("--csv-dir", default="results/stage4_analysis/systematic_behaviour/csv")
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--min-accounts", type=int, default=10)
    ap.add_argument("--min-coverage", type=float, default=50.0)
    ap.add_argument("--synthetic", action="store_true",
                    help="Measure the rejection rates on the real graphs and volumes instead.")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--synthetic-out", default="results/stage4_analysis/benchmarks/network_hate_contribution_synthetic_{dataset}.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.summary:
        s = summarise(Path(args.csv_dir))
        s.to_csv(Path(args.csv_dir) / "network_hate_contribution_summary.csv", index=False)
        print(s.to_string(index=False))
        return
    if args.cg_root:
        assortativity.CG_ROOT = args.cg_root
    args.timeline = args.timeline or f"datasets/{args.dataset}_full_posts.csv"
    (synthetic if args.synthetic else analyse)(args)


if __name__ == "__main__":
    main()

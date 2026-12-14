"""Measure the shape of each community's co-action network: density, centralization against random graphs, k-core.
Usage: python stage4_analysis/method/systematic_behaviour/network_position.py --dataset uae --pipeline-csv results/stage3_hate/uae_full.csv --out-prefix results/stage4_analysis/uae_full
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
import assortativity  # noqa: E402
from assortativity import coaction_graph  # noqa: E402
from common import EXCLUDED, community_coverage, read_languages, test_rng  # noqa: E402


def shape_metrics(g: nx.Graph, n_null: int, rng: np.random.Generator) -> dict:
    """Tell whether a community is a star or a mesh, and whether it has a periphery to be marginal in: degree
    centralization against random graphs of the same size and density (`centralization_z`), and the share of accounts
    in the innermost k-core (near 1 means no periphery).

    :param g: [nx.Graph] Subgraph of the community.
    :param n_null: [int] Random graphs.
    :param rng: [np.random.Generator] Generator of this test.
    :return: [dict] Density, centralization with its null mean and z, k_max and share in the innermost core.
    """
    n, m = g.number_of_nodes(), g.number_of_edges()
    if n < 3:
        return {}
    deg = np.array([d for _, d in g.degree()])
    denom = (n - 1) * (n - 2)
    c = float((deg.max() - deg).sum() / denom)
    null = np.empty(n_null)
    for i in range(n_null):
        r = nx.gnm_random_graph(n, m, seed=int(rng.integers(1 << 31)))
        rd = np.array([d for _, d in r.degree()])
        null[i] = (rd.max() - rd).sum() / denom
    core = np.array(list(nx.core_number(g).values()))
    sd = null.std()
    return {"density": float(nx.density(g)), "centralization": c,
            "centralization_null": float(null.mean()),
            "centralization_z": float((c - null.mean()) / sd) if sd > 0 else np.nan,
            "k_max": int(core.max()), "share_in_max_core": float((core == core.max()).mean())}


def account_hate_rate(pipeline_csv: str, min_posts: int) -> pd.DataFrame:
    """Count, per coordinated account, its posts naming a reportable group and the share flagged as hate.

    A rate, not "any hateful post", which saturates with volume at this detector's precision.

    :param pipeline_csv: [str] Stage-3 output of the operation.
    :param min_posts: [int] Posts an account needs.
    :return: [pd.DataFrame] identity_posts, hate_rate and hateful_posts per account.
    """
    d = pd.read_csv(pipeline_csv, usecols=lambda c: c in {"user", "isControl", "community",
                                                          "groups", "is_hate"})
    d = d[~d["isControl"].astype(bool)].dropna(subset=["community"])
    groups = d["groups"].astype(str).str.split("|")
    reportable = groups.apply(lambda gs: any(g and g not in ("nan", "None") and g not in EXCLUDED
                                             for g in gs))
    d = d[reportable].assign(user=lambda x: x["user"].astype(str),
                             hate=lambda x: (x["is_hate"] == True).astype(float))
    t = d.groupby("user").agg(identity_posts=("hate", "size"), hate_rate=("hate", "mean"),
                              hateful_posts=("hate", "sum"))
    return t[t["identity_posts"] >= min_posts]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="Operation, to locate its network.")
    ap.add_argument("--pipeline-csv", required=True, help="Stage-3 output, e.g. results/stage3_hate/uae_full.csv")
    ap.add_argument("--out-prefix", required=True, help="Corpus and stage-4 root: results/stage4_analysis/uae_full")
    ap.add_argument("--timeline", default=None,
                    help="Corpus CSV with every post. Defaults to datasets/<dataset>_full_posts.csv. "
                         "Gives community membership and language coverage.")
    ap.add_argument("--cg-root", default=None,
                    help="CoordGalaxy root holding results/<dataset>/. Without it, $CG_ROOT or "
                         "networks/CoordGalaxy, as in assortativity.py.")
    ap.add_argument("--n-null", type=int, default=200,
                    help="Random graphs of the same size and density the centralization of a "
                         "community is read against.")
    ap.add_argument("--min-posts", type=int, default=3,
                    help="Posts naming a reportable group an account needs before its hate rate "
                         "is read, as for per-account rates elsewhere in stage 4.")
    ap.add_argument("--min-accounts", type=int, default=10,
                    help="Accounts with a hate rate a community needs before it is measured.")
    ap.add_argument("--min-coverage", type=float, default=50.0,
                    help="Drop communities the pipeline reads below this share of their posts.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cg_root:
        assortativity.CG_ROOT = args.cg_root

    t0 = time.time()
    rng = test_rng(args.seed, "centralization")
    base = Path(args.out_prefix)
    csv_dir = base.parent / "systematic_behaviour" / "csv"
    for _d in (csv_dir, base.parent / "log"):
        _d.mkdir(parents=True, exist_ok=True)
    timeline = args.timeline or f"datasets/{args.dataset}_full_posts.csv"

    G = coaction_graph(args.dataset)
    rate = account_hate_rate(args.pipeline_csv, args.min_posts)
    tl = pd.read_csv(timeline, usecols=["user", "community", "isControl"])
    tl = tl[~tl["isControl"].astype(bool)].dropna(subset=["community"])
    tl["user"] = tl["user"].astype(str)
    membership = tl.groupby("user")["community"].first()
    # Coverage guard, with the languages this corpus was read in (from its stage-3 file).
    coverage = community_coverage(timeline, read_languages(args.pipeline_csv))

    print(f"=== {args.dataset} | network shape | {args.n_null} random graphs ===")
    print(f"    graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges (union of the 5 layers)")
    print(f"    accounts with >= {args.min_posts} posts naming a reportable group: {len(rate):,}\n")
    rows, skipped = [], []
    for com, s in membership.groupby(membership):
        in_graph = [u for u in s.index if u in G]
        tested = [u for u in in_graph if u in rate.index]
        if len(tested) < args.min_accounts:
            continue
        if coverage.get(com, 0.0) < args.min_coverage:
            skipped.append(f"c{int(com)} coverage {coverage.get(com, 0.0):.1f}%")
            continue
        # Degree on the whole community subgraph, silent accounts included.
        g = G.subgraph(in_graph)
        deg = pd.Series(dict(g.degree(tested)))
        if deg.nunique() == 1:
            skipped.append(f"c{int(com)} every account has degree {int(deg.iloc[0])} (complete graph)")
            continue
        rows.append({"community": int(com), "accounts_in_graph": len(in_graph),
                     "accounts_tested": len(tested), "edges": g.number_of_edges(),
                     **shape_metrics(g, args.n_null, rng),
                     "median_degree": float(np.median(deg.reindex(tested).to_numpy()))})

    out = pd.DataFrame(rows)
    if out.empty:
        print("    no community to measure")
        return
    out = out.sort_values("accounts_tested", ascending=False)
    print(out[["community", "accounts_tested", "median_degree", "density", "centralization",
               "centralization_z", "share_in_max_core"]].round(3).to_string(index=False))
    if skipped:
        print("    not measured: " + "; ".join(skipped))
    out.to_csv(csv_dir / f"{base.name}_network_position.csv", index=False)
    print(f"    saved -> {csv_dir}/{base.name}_network_position.csv  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()

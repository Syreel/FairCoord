"""Measure, per community and group, the assortativity of hostility and target share on the co-action network.
Usage:
    python stage4_analysis/method/systematic_behaviour/assortativity.py --dataset uae \
        --pipeline-csv results/stage3_hate/uae_full.csv --timeline datasets/uae_full_posts.csv \
        --out-prefix results/stage4_analysis/uae_full
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import networkx as nx
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import EXCLUDED, benjamini_hochberg, centred_p, community_coverage, read_languages, test_rng  # noqa: E402

# CoordGalaxy root: --cg-root, then $CG_ROOT, then networks/CoordGalaxy in the repository.
DEFAULT_CG_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "networks", "CoordGalaxy"))
CG_ROOT = os.environ.get("CG_ROOT", DEFAULT_CG_ROOT)


def find_graph(dataset: str) -> str:
    """Find the multiplex co-action graph CoordGalaxy saved for an operation.

    :param dataset: [str] Operation.
    :return: [str] Path of multiplex_graph.txt.
    """
    hits = glob.glob(f"{CG_ROOT}/results/{dataset}/**/multi_co_action/**/graph/multiplex_graph.txt", recursive=True)
    if not hits:
        why = "the root does not exist" if not os.path.isdir(CG_ROOT) else "the root is there, the dataset is not"
        raise FileNotFoundError(
            f"multiplex_graph.txt not found for {dataset} under {CG_ROOT} ({why}). "
            f"Point at the root with --cg-root or CG_ROOT, or rebuild the network with "
            f"stage1_coordination/method/run_coordgalaxy.py")
    return hits[0]


def parse_multiplex(path: str) -> tuple[list[tuple[str, str, str]], set[str]]:
    """Read the edges and actors of a multiplex graph. Attribute columns are ignored: the coefficients are computed
    unweighted, as in the standard definition.

    :param path: [str] Path of multiplex_graph.txt.
    :return: [tuple] Edges as (a, b, layer), and the set of actors.
    """
    edges, actors, section = [], set(), None
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                section = line.lstrip("#").strip().upper()
                continue
            if section == "ACTORS":
                actors.add(line.split(",")[0])
            elif section == "EDGES":
                parts = line.split(",")
                if len(parts) >= 3:
                    edges.append((parts[0], parts[1], parts[2]))
    return edges, actors


def coaction_graph(dataset: str) -> nx.Graph:
    """Build the co-action network of an operation: the five layers collapsed, without self-loops.

    :param dataset: [str] Operation.
    :return: [nx.Graph] Undirected graph on every actor, nodes as strings in sorted order.
    """
    edges, actors = parse_multiplex(find_graph(dataset))
    G = nx.Graph()
    G.add_nodes_from(sorted(str(a) for a in actors))
    G.add_edges_from((str(a), str(b)) for a, b, _ in edges)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def account_group_shares(pipeline_csv: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute, per coordinated account, its community and mean hostility, and the share of each group in its posts
    weighted by p_hate.

    A numeric attribute per group, so the target runs on the same accounts and with the same
    estimator as the hostility. Weighted by p_hate because naming a group is not attacking it.

    :param pipeline_csv: [str] Stage-3 output of the operation.
    :return: [tuple] Attributes (community, mean_toxicity, n_posts) and shares (accounts x groups).
    """
    d = pd.read_csv(pipeline_csv,
                    usecols=lambda c: c in {"user", "community", "isControl", "groups", "p_hate"})
    d["isControl"] = d["isControl"].astype(bool)
    # Hostility = percentile rank of p_hate over the whole corpus.
    d["hostility"] = d["p_hate"].rank(pct=True)
    coord = d[~d["isControl"]].dropna(subset=["community"])
    coord = coord[coord["hostility"].notna()]
    attrs = coord.groupby("user").agg(community=("community", "first"),
                                      mean_toxicity=("hostility", "mean"),
                                      n_posts=("hostility", "size"))
    ex = coord.assign(g=coord["groups"].astype(str).str.split("|")).explode("g")
    ex = ex[(ex["g"].str.len() > 0) & (~ex["g"].isin(["nan", "", "None"]))
            & (~ex["g"].isin(EXCLUDED))]
    # A post naming two groups counts for both, as everywhere else in the pipeline.
    w = ex.groupby(["user", "g"])["p_hate"].sum().unstack(fill_value=0.0)
    total = w.sum(axis=1)
    shares = w.div(total.where(total > 0), axis=0).reindex(attrs.index)
    return attrs, shares


def edge_assortativity(values: np.ndarray, u: np.ndarray, w: np.ndarray, n_perm: int,
                       rng: np.random.Generator, chunk: int = 100) -> dict:
    """Compute Newman's numeric assortativity, the Pearson correlation of the attribute at the two ends of every edge
    (each edge counted both ways), with its null from shuffling the attribute among the nodes, vectorised over shuffles.

    :param values: [np.ndarray] Attribute of each node.
    :param u: [np.ndarray] First node of each edge.
    :param w: [np.ndarray] Second node of each edge.
    :param n_perm: [int] Shuffles.
    :param rng: [np.random.Generator] Generator of this test.
    :param chunk: [int] Shuffles computed together.
    :return: [dict] Coefficient, z, p, detectable effect (1.96 null sd) and null mean.
    """
    if len(u) < 3 or np.std(values) == 0:
        return {"r_assort": np.nan, "z_assort": np.nan, "p_assort": np.nan, "detectable_assort": np.nan,
                "null_mean_assort": np.nan}

    def coef(a: np.ndarray) -> np.ndarray:
        """Newman's numeric assortativity for each row of `a` (one attribute vector per row),
        over the edge list (u, w); vectorised so the whole null is computed in one call."""
        a = np.atleast_2d(a)
        au, aw = a[:, u], a[:, w]
        m = (au.sum(axis=1) + aw.sum(axis=1)) / (2 * len(u))
        du, dw = au - m[:, None], aw - m[:, None]
        return 2 * (du * dw).sum(axis=1) / ((du ** 2).sum(axis=1) + (dw ** 2).sum(axis=1))

    obs = float(coef(values)[0])
    null = np.concatenate([coef(rng.permuted(np.tile(values, (min(chunk, n_perm - s), 1)), axis=1))
                           for s in range(0, n_perm, chunk)])
    sd = null.std()
    p = centred_p(obs, null)
    return {"r_assort": obs, "z_assort": float((obs - null.mean()) / sd) if sd > 0 else np.nan,
            "p_assort": float(p), "detectable_assort": float(1.96 * sd),
            "null_mean_assort": float(null.mean())}


def fast_numeric_assortativity(sub: nx.Graph, values: dict, n_perm: int,
                               rng: np.random.Generator) -> dict:
    """Compute Newman's numeric coefficient on a community's subgraph, with its within-subgraph shuffled null.

    Uses `edge_assortativity`, which matches networkx to ten decimals.

    :param sub: [nx.Graph] Subgraph of the community.
    :param values: [dict] Attribute of each node; nodes without one are left out.
    :param n_perm: [int] Shuffles.
    :param rng: [np.random.Generator] Generator of this test.
    :return: [dict] Coefficient, z, p, null mean and sd, detectable effect, nodes and edges.
    """
    nodes = sorted(n for n in sub.nodes if values.get(n) is not None and not pd.isna(values.get(n)))
    idx = {n: i for i, n in enumerate(nodes)}
    pairs = sorted(tuple(sorted((idx[a], idx[b]))) for a, b in sub.subgraph(nodes).edges() if a != b)
    empty = {"r": np.nan, "z": np.nan, "p": np.nan, "null_mean": np.nan, "null_sd": np.nan,
             "detectable": np.nan, "n_nodes": len(nodes), "n_edges": len(pairs)}
    if len(pairs) < 3:
        return empty
    e = np.array(pairs, dtype=int)
    v = np.array([values[n] for n in nodes], dtype=float)
    r = edge_assortativity(v, e[:, 0], e[:, 1], n_perm, rng)
    if np.isnan(r["r_assort"]):
        return empty
    return {"r": r["r_assort"], "z": r["z_assort"], "p": r["p_assort"],
            "null_mean": r["null_mean_assort"], "null_sd": r["detectable_assort"] / 1.96,
            "detectable": r["detectable_assort"], "n_nodes": len(nodes), "n_edges": len(pairs)}


# Columns of the output, in order.
COLUMNS = ["community", "group", "n_accounts", "n_edges", "accounts_naming", "r_toxicity", "z_toxicity", "p_toxicity",
           "detectable_toxicity", "r_target", "z_target", "p_target", "null_mean_target", "detectable_target",
           "q_target"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Operation name, used only to locate the network.")
    parser.add_argument("--cg-root", default=None,
                        help=f"CoordGalaxy root holding results/<dataset>/. Without it, "
                             f"$CG_ROOT or {DEFAULT_CG_ROOT}.")
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--n-perm", type=int, default=10000, help="Shuffles for the null.")
    parser.add_argument("--min-accounts", type=int, default=10, help="Accounts a community needs before it is analysed.")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--min-group-accounts", type=int, default=5,
                        help="Accounts of a community that must give a group non-zero weight before it "
                             "is measured. Below this the attribute is near-constant and its null "
                             "collapses to zero width.")
    parser.add_argument("--timeline", default=None,
                        help="Corpus CSV with every post, for the coverage guard. Defaults to "
                             "datasets/<dataset>_full_posts.csv.")
    parser.add_argument("--min-coverage", type=float, default=50.0,
                        help="Drop communities the pipeline reads below this share of their posts.")
    parser.add_argument("--pipeline-csv", required=True, help="Stage-3 output of the operation.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.cg_root:
        global CG_ROOT
        CG_ROOT = args.cg_root

    rng_toxicity, rng_target = test_rng(args.seed, "toxicity_assortativity"), test_rng(args.seed, "target_assortativity")
    base = Path(args.out_prefix)
    # Outputs go to systematic_behaviour/; --out-prefix names only the corpus.
    csv_dir = base.parent / "systematic_behaviour" / "csv"
    plot_dir = base.parent / "systematic_behaviour" / "plots"
    for _d in (csv_dir, plot_dir, base.parent / "log"):
        _d.mkdir(parents=True, exist_ok=True)
    csv_p = str(csv_dir / base.name)
    t0 = time.time()

    edges, actors = parse_multiplex(find_graph(args.dataset))
    attrs, shares = account_group_shares(args.pipeline_csv)

    G = nx.Graph()
    G.add_nodes_from(sorted(actors))   # a fixed order, so that the permutation null does not depend on the hash seed
    G.add_edges_from((a, b) for a, b, _ in edges)

    known = attrs.index.intersection(list(G.nodes))
    print(f"=== {args.dataset} | Newman assortativity (share target) ===")
    print(f"    graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges (union of the 5 layers)")
    print(f"    accounts with attributes: {len(known):,} | groups measured: "
          f"{', '.join(shares.columns)}\n")

    rows = []
    comm_sizes = attrs.loc[known, "community"].value_counts()
    # Coverage guard, with the languages this corpus was read in (from its stage-3 file).
    timeline = args.timeline or f"datasets/{args.dataset}_full_posts.csv"
    cov = community_coverage(timeline, read_languages(args.pipeline_csv))
    big = list(comm_sizes[comm_sizes >= args.min_accounts].index)
    low = [c for c in big if cov.get(c, 0.0) < args.min_coverage]
    if low:
        print("    excluded, pipeline reads under "
              f"{args.min_coverage:.0f}% of their posts: "
              + ", ".join(f"c{int(c)} {cov.get(c, 0.0):.1f}%" for c in low))
    community_of = attrs.loc[known, "community"]
    for community in [c for c in big if c not in low][: args.top_n]:
        members = list(community_of.index[community_of == community])
        sub = G.subgraph(members)
        tox = fast_numeric_assortativity(sub, attrs["mean_toxicity"].to_dict(), args.n_perm, rng_toxicity)
        # One numeric coefficient per group, on exactly the nodes the hostility uses.
        for group in shares.columns:
            col = shares.loc[members, group].fillna(0.0)
            if int((col > 0).sum()) < args.min_group_accounts:
                continue
            g = fast_numeric_assortativity(sub, col.to_dict(), args.n_perm, rng_target)
            rows.append({
                "community": community, "group": group, "n_accounts": len(members),
                "n_edges": tox["n_edges"], "accounts_naming": int((col > 0).sum()),
                "r_toxicity": tox["r"], "z_toxicity": tox["z"], "p_toxicity": tox["p"],
                "detectable_toxicity": tox["detectable"],
                "r_target": g["r"], "z_target": g["z"], "p_target": g["p"],
                "null_mean_target": g["null_mean"], "detectable_target": g["detectable"],
            })

    if not rows:
        # Nothing passed the filters: an empty table with the columns, so that readers of the file still work.
        pd.DataFrame(columns=COLUMNS).to_csv(f"{csv_p}_assortativity.csv", index=False)
        print(f"  no community passes the filters: empty {csv_p}_assortativity.csv")
        return
    res = pd.DataFrame(rows).sort_values("n_accounts", ascending=False)
    # One test per (community, group): BH across all of them.
    res["q_target"] = benjamini_hochberg(res["p_target"].to_numpy())
    print("--- per community (r>0 = connected accounts resemble each other) ---")
    print(res.to_string(index=False, float_format=lambda x: f"{x:+.3f}", na_rep="  -  "))
    res.to_csv(f"{csv_p}_assortativity.csv", index=False)
    print(f"\nSaved {csv_p}_assortativity.csv")
    print(f"[{time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

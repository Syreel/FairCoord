"""Rerun glouvain on the saved multiplex network and compare each partition with the one used (adjusted Rand index).
Usage: PYTHONDONTWRITEBYTECODE=1 python stage1_coordination/benchmarks/partition_stability.py --operation uae --runs 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from build_posts_dataset import community_per_account, find_multiplex_file  # noqa: E402
from config import COORDGALAXY, GLOUVAIN, OPERATIONS, PARTITION, ROOT, use_coordgalaxy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--operation", required=True, choices=OPERATIONS)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--results-root", default=str(COORDGALAXY / "results"))
    ap.add_argument("--out", default=None, help="Default: results/stage1_coordination/<operation>_partition_stability.csv")
    args = ap.parse_args()
    op = args.operation

    use_coordgalaxy()
    from Objects.CDAlgorithm.CDAlgorithm import CDAlgorithm
    from utils.Checkpoint.Checkpoint import Checkpoint
    from utils.ConversionManager.ConversionManager import ConversionManager

    adopted = find_multiplex_file(args.results_root, op, f"community/{PARTITION}/user_dataframe/com_df.csv")
    reference = community_per_account(pd.read_csv(adopted))
    graph = Checkpoint().read_multiplex_network(find_multiplex_file(args.results_root, op, "graph/multiplex_graph.txt"))
    cda = CDAlgorithm("glouvain", GLOUVAIN)
    converter = ConversionManager()

    rows = []
    for run in range(1, args.runs + 1):
        labels = community_per_account(converter.to_df(cda.compute_communities(graph)))
        shared = reference.index.intersection(labels.index)
        ref, new = reference.loc[shared], labels.loc[shared]
        rows.append({"operation": op, "run": run, "accounts": len(shared),
                     "communities_reference": ref.nunique(), "communities_run": new.nunique(),
                     "ari_with_reference": adjusted_rand_score(ref, new)})
        print(f"{op} run {run}: ARI {rows[-1]['ari_with_reference']:.3f} on {len(shared):,} accounts", flush=True)

    out = Path(args.out) if args.out else ROOT / "results" / "stage1_coordination" / f"{op}_partition_stability.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

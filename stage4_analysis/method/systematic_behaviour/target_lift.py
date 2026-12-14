"""Test whether a community splits its hate across the groups differently from the rest of its operation (target lift).
Usage: python stage4_analysis/method/systematic_behaviour/target_lift.py --input results/stage3_hate/uae_full.csv \
           --out-prefix results/stage4_analysis/uae_full   (systematic_behaviour/csv/<op>_full_target_lift.csv)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import benjamini_hochberg, drop_low_coverage, explode_groups, load, test_rng, two_sided_p  # noqa: E402


def target_lift_by_community(d: pd.DataFrame, n_perm: int, top_n: int,
                              rng: np.random.Generator, min_accounts: int = 10) -> pd.DataFrame:
    """Test whether a community concentrates on a group more than chance, by shuffling the community labels of the
    accounts. Coordinated accounts only: a community is the set of its coordinated accounts, and the control accounts
    CoordGalaxy places in it stay on the control side.

    :param d: [pd.DataFrame] Posts of load.
    :param n_perm: [int] Permutations.
    :param top_n: [int] Communities tested, the most attacking first.
    :param rng: [np.random.Generator] Generator of this test.
    :param min_accounts: [int] Attacking accounts a community needs to be tested.
    :return: [pd.DataFrame] Lift, null and q of each community and group.
    """
    hits = explode_groups(d[(~d["isControl"]) & d["hit"]]).dropna(subset=["community"])
    if hits.empty or hits["community"].nunique() < 2:
        return pd.DataFrame()

    groups = sorted(hits["g"].unique())
    g_index = {g: i for i, g in enumerate(groups)}
    user_comm = hits.groupby("user")["community"].first()
    users = user_comm.index.to_numpy()
    u_index = {u: i for i, u in enumerate(users)}

    # counts[u, g] = attacks by account u on group g; the permutation moves whole rows (accounts).
    counts = np.zeros((len(users), len(groups)))
    np.add.at(counts, (hits["user"].map(u_index).to_numpy(),
                       hits["g"].map(g_index).to_numpy()), 1)

    comm_codes, comm_uniq = pd.factorize(user_comm.to_numpy())
    per_comm_total = np.zeros(len(comm_uniq))
    np.add.at(per_comm_total, comm_codes, counts.sum(axis=1))
    # Attacking accounts per community: the test permutes accounts, so they set its resolution.
    attackers = np.bincount(comm_codes, minlength=len(comm_uniq))
    eligible = np.where(attackers >= min_accounts)[0]
    if len(eligible) == 0:
        return pd.DataFrame()
    keep = eligible[np.argsort(per_comm_total[eligible])[::-1][:top_n]]

    def lift_matrix(codes: np.ndarray) -> np.ndarray:
        """Lift (pp) of each community and group for one assignment of community codes to accounts."""
        # Leave-one-out baseline: otherwise a dominant community is compared with itself.
        mat = np.zeros((len(comm_uniq), len(groups)))
        np.add.at(mat, codes, counts)
        totals = mat.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            rates = np.where(totals > 0, mat / totals * 100, 0.0)
            others = mat.sum(axis=0)[None, :] - mat
            others_tot = mat.sum() - totals
            base = np.where(others_tot > 0, others / others_tot * 100, 0.0)
        return rates - base

    # Lift = the community's share of attacks on a group minus the rest of the operation's share,
    # in percentage points. The null reassigns community labels among the same accounts.
    observed = lift_matrix(comm_codes)
    null = np.empty((n_perm, len(keep), len(groups)))
    codes = comm_codes.copy()
    for p in range(n_perm):
        rng.shuffle(codes)
        null[p] = lift_matrix(codes)[keep]

    rows = []
    for a, ci in enumerate(keep):
        for j, g in enumerate(groups):
            obs = observed[ci, j]
            sd = null[:, a, j].std()
            rows.append({"community": comm_uniq[ci], "n_hits": int(per_comm_total[ci]),
                         "n_accounts": int(attackers[ci]),
                         "target": g, "observed_lift_pp": obs,
                         "null_mean_pp": null[:, a, j].mean(), "null_sd_pp": sd,
                         "z": (obs - null[:, a, j].mean()) / (sd or np.nan),
                         "p": two_sided_p(obs, null[:, a, j])})
    out = pd.DataFrame(rows)
    out["q_fdr"] = benjamini_hochberg(out["p"].to_numpy())
    return out.sort_values("p")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output, e.g. results/stage3_hate/uae_full.csv")
    ap.add_argument("--out-prefix", required=True,
                    help="<results dir>/<corpus>: the csv goes to <results dir>/systematic_behaviour/csv/")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--min-accounts", type=int, default=10,
                    help="Attacking accounts a community needs before its target lift is tested.")
    ap.add_argument("--timeline", default=None,
                    help="Corpus CSV with every post. Defaults to datasets/<corpus>_posts.csv. "
                         "Used only to measure how much of each community the pipeline reads.")
    ap.add_argument("--min-coverage", type=float, default=50.0,
                    help="Drop coordinated communities read below this share of their posts.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = Path(args.out_prefix)
    out_dir = base.parent / "systematic_behaviour" / "csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load(args.input)
    d = drop_low_coverage(d, args.timeline or f"datasets/{base.name}_posts.csv", args.min_coverage)
    t0 = time.time()
    print(f"=== {args.input} | {args.n_perm:,} permutations, account level ===")
    print(f"    {len(d):,} selected posts, {int(d['hit'].sum()):,} hateful, "
          f"{d['user'].nunique():,} accounts\n")

    print("TARGET LIFT - does a community pick a different group than its operation?")
    t = target_lift_by_community(d, args.n_perm, args.top_n, test_rng(args.seed, "target_lift"), args.min_accounts)
    if t.empty:
        print("    not enough communities\n")
    else:
        sig = t[t["q_fdr"] < 0.05]
        print(f"    {len(sig)} of {len(t)} cells significant at q<0.05")
        print(t.head(10).round(3).to_string(index=False), "\n")
        t.to_csv(out_dir / f"{base.name}_target_lift.csv", index=False)
        print(f"    saved -> {out_dir}/{base.name}_target_lift.csv")
    print(f"    {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

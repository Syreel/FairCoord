"""Test whether coordinated and control accounts split their hate across the groups differently (account permutations).
Usage: python stage4_analysis/method/fairness/target_distribution.py --input results/stage3_hate/uae_full.csv \
           --out-prefix results/stage4_analysis/uae_full   (fairness/csv/<op>_full_target_{distribution,divergence}.csv)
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


def target_distribution_by_side(d: pd.DataFrame, n_perm: int,
                              rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Test the share of each group among the hateful posts of the two sides, and the total-variation distance
    between their whole target distributions, by shuffling isControl across accounts.

    :param d: [pd.DataFrame] Posts of load.
    :param n_perm: [int] Permutations.
    :param rng: [np.random.Generator] Generator of this test.
    :return: [tuple] Shares, difference and q per group; total variation, its null and p.
    """
    hits = explode_groups(d[d["hit"]])
    if hits.empty:
        return pd.DataFrame(), {}
    groups = sorted(hits["g"].unique())
    g_index = {g: i for i, g in enumerate(groups)}
    user_ctrl = hits.groupby("user")["isControl"].first()
    users = user_ctrl.index.to_numpy()
    u_index = {u: i for i, u in enumerate(users)}
    counts = np.zeros((len(users), len(groups)))
    np.add.at(counts, (hits["user"].map(u_index).to_numpy(),
                       hits["g"].map(g_index).to_numpy()), 1)
    ctrl = user_ctrl.to_numpy().astype(bool)

    def shares(mask: np.ndarray) -> np.ndarray:
        """Percentage of the selected accounts' attacks that fall on each group."""
        tot = counts[mask].sum(axis=0)
        return tot / tot.sum() * 100 if tot.sum() else np.zeros(len(groups))

    n_c, n_t = counts[~ctrl].sum(axis=0), counts[ctrl].sum(axis=0)
    obs_c, obs_t = shares(~ctrl), shares(ctrl)
    obs_diff, obs_tv = obs_c - obs_t, np.abs(obs_c - obs_t).sum() / 2
    null_diff = np.empty((n_perm, len(groups)))
    null_tv = np.empty(n_perm)
    perm = ctrl.copy()
    for i in range(n_perm):
        rng.shuffle(perm)
        a, b = shares(~perm), shares(perm)
        null_diff[i] = a - b
        null_tv[i] = np.abs(a - b).sum() / 2

    rows = []
    for j, g in enumerate(groups):
        sd = null_diff[:, j].std()
        rows.append({"target": g, "coordinated_n": int(n_c[j]), "control_n": int(n_t[j]),
                     "coordinated_share_pct": obs_c[j],
                     "control_share_pct": obs_t[j], "diff_pp": obs_diff[j],
                     "z": (obs_diff[j] - null_diff[:, j].mean()) / (sd or np.nan),
                     "p": two_sided_p(obs_diff[j], null_diff[:, j])})
    out = pd.DataFrame(rows)
    out["q_fdr"] = benjamini_hochberg(out["p"].to_numpy())
    # Total variation distance: the share of one side's hateful posts that would have to change
    # target to match the other. One-sided test, since TV is never negative.
    glob = {"total_variation_pp": obs_tv, "null_mean_pp": null_tv.mean(),
            "null_sd_pp": null_tv.std(), "p": float((null_tv >= obs_tv).mean()),
            "coordinated_n": int(n_c.sum()), "control_n": int(n_t.sum())}
    return out.sort_values("p"), glob


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output, e.g. results/stage3_hate/uae_full.csv")
    ap.add_argument("--out-prefix", required=True,
                    help="<results dir>/<corpus>: the csv go to <results dir>/fairness/csv/")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--timeline", default=None,
                    help="Corpus CSV with every post. Defaults to datasets/<corpus>_posts.csv. "
                         "Used only to measure how much of each community the pipeline reads.")
    ap.add_argument("--min-coverage", type=float, default=50.0,
                    help="Drop coordinated communities read below this share of their posts.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = Path(args.out_prefix)
    out_dir = base.parent / "fairness" / "csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load(args.input)
    d = drop_low_coverage(d, args.timeline or f"datasets/{base.name}_posts.csv", args.min_coverage)
    t0 = time.time()
    print(f"=== {args.input} | {args.n_perm:,} permutations, account level ===")
    print(f"    {len(d):,} selected posts, {int(d['hit'].sum()):,} hateful, "
          f"{d['user'].nunique():,} accounts\n")

    print("TARGET DISTRIBUTION - do the two sides hit different groups?")
    t, glob = target_distribution_by_side(d, args.n_perm, test_rng(args.seed, "target_distribution"))
    if t.empty:
        print("    no hateful posts\n")
    else:
        print(t.round(3).to_string(index=False))
        print(f"    total variation {glob['total_variation_pp']:.2f} pp "
              f"(null {glob['null_mean_pp']:.2f} +/- {glob['null_sd_pp']:.2f}), p={glob['p']:.4f}\n")
        t.to_csv(out_dir / f"{base.name}_target_distribution.csv", index=False)
        pd.DataFrame([glob]).to_csv(out_dir / f"{base.name}_target_divergence.csv", index=False)
        print(f"    saved -> {out_dir}/{base.name}_target_distribution.csv, {base.name}_target_divergence.csv")
    print(f"    {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

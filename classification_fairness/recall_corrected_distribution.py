"""Rerun the stage-4 target distribution with each hateful post weighted by 1/end-to-end recall of its group.
Usage: python classification_fairness/recall_corrected_distribution.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402
from common import benjamini_hochberg, drop_low_coverage, explode_groups, load, two_sided_p  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the Wilson score interval for k successes out of n.

    :param k: [int] Successes.
    :param n: [int] Trials.
    :param z: [float] Normal quantile (1.96 for 95%).
    :return: [tuple] Lower and upper bound, NaN when n is 0.
    """
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def distribution(d: pd.DataFrame, weight: dict, n_perm: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Compare the target distributions of the two sides as target_distribution.target_distribution_by_side does,
    with each hateful post counted once per group with the weight of that group.

    :param d: [pd.DataFrame] Posts of an operation, as common.load returns them.
    :param weight: [dict] Weight of each group; missing groups weigh 1.
    :param n_perm: [int] Permutations of the side labels.
    :param seed: [int] Seed of the permutations.
    :return: [tuple] One row per group (shares, difference, p and q), and the total variation with its p.
    """
    rng = np.random.default_rng(seed)
    hits = explode_groups(d[d["hit"]])
    groups = sorted(hits["g"].unique())
    gi = {g: i for i, g in enumerate(groups)}
    user_ctrl = hits.groupby("user")["isControl"].first()
    ui = {u: i for i, u in enumerate(user_ctrl.index)}
    counts = np.zeros((len(ui), len(groups)))
    np.add.at(counts, (hits["user"].map(ui).to_numpy(), hits["g"].map(gi).to_numpy()),
              hits["g"].map(weight).fillna(1.0).to_numpy())
    ctrl = user_ctrl.to_numpy().astype(bool)

    def shares(m: np.ndarray) -> np.ndarray:
        """Percentage of the selected accounts' attacks that fall on each group."""
        t = counts[m].sum(axis=0)
        return t / t.sum() * 100

    oc, ot = shares(~ctrl), shares(ctrl)
    diff, tv = oc - ot, np.abs(oc - ot).sum() / 2
    nd, ntv, perm = np.empty((n_perm, len(groups))), np.empty(n_perm), ctrl.copy()
    for i in range(n_perm):
        rng.shuffle(perm)
        a, b = shares(~perm), shares(perm)
        nd[i], ntv[i] = a - b, np.abs(a - b).sum() / 2
    t = pd.DataFrame({"target": groups, "coordinated_share_pct": oc, "control_share_pct": ot,
                      "diff_pp": diff, "p": [two_sided_p(diff[j], nd[:, j]) for j in range(len(groups))]})
    t["q_fdr"] = benjamini_hochberg(t["p"].to_numpy())
    return t, {"total_variation_pp": tv, "tv_p": float((ntv >= tv).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--recall-csv", default="results/classification_fairness/chain_fairness.csv")
    ap.add_argument("--benchmark", default="HateXplain test",
                    help="Whose recalls to use: English corpora take the English benchmark.")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/classification_fairness/recall_corrected_distribution.csv")
    args = ap.parse_args()

    r = pd.read_csv(args.recall_csv)
    r = r[(r["benchmark"] == args.benchmark) & r["step"].str.startswith("pipeline")]
    rec = {}
    for _, row in r.iterrows():
        k = int(round(row["tpr"] * row["positives"]))
        lo, hi = wilson(k, int(row["positives"]))
        rec[row["group"]] = (row["tpr"], lo, hi, int(row["positives"]))
    print("end-to-end recall used (point, 95% interval, true cases):")
    for g, (p, lo, hi, n) in rec.items():
        print(f"  {g:13s} {p:.3f}  [{lo:.3f}, {hi:.3f}]  n={n}")

    # Scenarios: observed; corrected at the point estimate; and each group moved to either bound
    # of its interval with the others at the point -- the uncertainty that matters is per group.
    scen = {"observed": {g: 1.0 for g in rec},
            "corrected, point": {g: 1 / v[0] for g, v in rec.items()}}
    for g, (_, lo, hi, _) in rec.items():
        for tag, val in (("low", lo), ("high", hi)):
            w = dict(scen["corrected, point"])
            w[g] = 1 / val
            scen[f"corrected, {g} at {tag} bound"] = w

    rows = []
    for corpus in args.corpora:
        d = drop_low_coverage(load(f"{args.hate_dir}/{corpus}_full.csv"),
                              f"datasets/{corpus}_full_posts.csv", 50.0)
        for name, w in scen.items():
            t, glob = distribution(d, w, args.n_perm, args.seed)
            t["corpus"], t["scenario"] = corpus, name
            t["tv_pp"], t["tv_p"] = glob["total_variation_pp"], glob["tv_p"]
            rows.append(t)
        print(f"{corpus}: done")

    out = pd.concat(rows, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    for corpus, c in out.groupby("corpus", sort=False):
        print(f"\n=== {corpus} ===")
        key = c[c["scenario"].isin(["observed", "corrected, point"])]
        print(key[["scenario", "target", "coordinated_share_pct", "control_share_pct", "diff_pp",
                   "q_fdr"]].round(3).to_string(index=False))
        s = c.groupby("scenario").agg(tv_pp=("tv_pp", "first"), tv_p=("tv_p", "first"),
                                      significant=("q_fdr", lambda q: int((q < 0.05).sum())))
        obs = c[c["scenario"] == "observed"].set_index("target")["diff_pp"]
        s["sign_flips_vs_observed"] = [int((np.sign(c[c["scenario"] == sc].set_index("target")["diff_pp"])
                                           != np.sign(obs)).sum()) for sc in s.index]
        print("\n" + s.round(3).to_string())
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

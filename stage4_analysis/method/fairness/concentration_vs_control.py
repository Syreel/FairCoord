"""Test whether each community concentrates its hate on fewer groups than matched control accounts.
Usage: python stage4_analysis/method/fairness/concentration_vs_control.py --input results/stage3_hate/uae_full.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import benjamini_hochberg, drop_low_coverage, explode_groups, load  # noqa: E402

# Strata of attacks per account: 1, 2, 3-5, 6-10, 11+.
BINS = np.array([1, 2, 3, 6, 11])


def concentration(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute concentration (1 - Miller-Madow entropy / log K) and maximin (the top group's share).

    :param counts: [np.ndarray] Attacks per group in the last axis (K groups).
    :return: [tuple] Concentration and maximin, over the other axes.
    """
    n = counts.sum(axis=-1)
    s = counts / n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(s > 0, s * np.log(s), 0).sum(axis=-1)
    h = h + ((s > 0).sum(axis=-1) - 1) / (2 * n)
    return 1.0 - np.minimum(h / np.log(counts.shape[-1]), 1.0), s.max(axis=-1)


def accounts(h: pd.DataFrame, groups: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Count each account's attacks per group and give its stratum, language x attacks per account.

    :param h: [pd.DataFrame] Attacks, one row per post and group.
    :param groups: [list] Groups, the columns.
    :return: [tuple] Counts (accounts x groups) and strata.
    """
    c = h.groupby(["user", "g"]).size().unstack(fill_value=0).reindex(columns=groups, fill_value=0)
    lang = h.groupby("user")["language"].agg(lambda s: s.mode().iat[0]).reindex(c.index)
    n = c.to_numpy().sum(axis=1)
    return c.to_numpy(float), (lang + ":" + pd.Series(np.searchsorted(BINS, n, side="right"),
                                                      index=c.index).astype(str)).to_numpy()


def matched_size(sa: np.ndarray, sb: np.ndarray) -> int:
    """Count the accounts a matched draw takes from each side.

    :param sa: [np.ndarray] Strata of the coordinated accounts.
    :param sb: [np.ndarray] Strata of the control accounts.
    :return: [int] Accounts per side.
    """
    return int(sum(min((sa == s).sum(), (sb == s).sum()) for s in np.unique(sa)))


def matched_sums(ca: np.ndarray, sa: np.ndarray, cb: np.ndarray, sb: np.ndarray, n_draws: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Sum the group counts of matched draws, as many accounts per side in each stratum.

    :param ca: [np.ndarray] Counts of the coordinated accounts.
    :param sa: [np.ndarray] Their strata.
    :param cb: [np.ndarray] Counts of the control accounts.
    :param sb: [np.ndarray] Their strata.
    :param n_draws: [int] Draws.
    :param rng: [np.random.Generator] Generator.
    :return: [np.ndarray] Counts, 2 sides x n_draws x K.
    """
    out = np.zeros((2, n_draws, ca.shape[1]))
    for s in np.unique(sa):
        a, b = np.flatnonzero(sa == s), np.flatnonzero(sb == s)
        k = min(len(a), len(b))
        if k == 0:
            continue
        for side, (pool, c) in enumerate(((a, ca), (b, cb))):
            idx = np.argsort(rng.random((n_draws, len(pool))), axis=1)[:, :k]   # without replacement
            out[side] += c[pool[idx]].sum(axis=1)
    return out


def test(ca, sa, cb, sb, n_draws: int, n_perm: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw matched samples for the observed labels and for `n_perm` relabellings within strata.

    :param ca: [np.ndarray] Counts of the coordinated accounts.
    :param sa: [np.ndarray] Their strata.
    :param cb: [np.ndarray] Counts of the control accounts.
    :param sb: [np.ndarray] Their strata.
    :param n_draws: [int] Draws.
    :param n_perm: [int] Relabellings.
    :param rng: [np.random.Generator] Generator of this community.
    :return: [tuple] Observed sums and null sums, as matched_sums with a leading axis of n_perm for the null.
    """
    obs = matched_sums(ca, sa, cb, sb, n_draws, rng)
    pool, ps = np.vstack([ca, cb]), np.r_[sa, sb]
    lab = np.r_[np.ones(len(ca), bool), np.zeros(len(cb), bool)]
    null = np.empty((n_perm,) + obs.shape)
    for j in range(n_perm):
        perm = lab.copy()
        for v in np.unique(ps):          # shuffle within strata: each side keeps its strata mix
            i = np.flatnonzero(ps == v)
            perm[i] = rng.permutation(perm[i])
        null[j] = matched_sums(pool[perm], ps[perm], pool[~perm], ps[~perm], n_draws, rng)
    return obs, null


def difference(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average over draws the coordinated minus control difference in concentration and maximin.

    :param sums: [np.ndarray] Output of matched_sums, possibly with leading axes.
    :return: [tuple] Difference in concentration and in maximin.
    """
    c, m = concentration(sums)
    return (c[..., 0, :] - c[..., 1, :]).mean(axis=-1), (m[..., 0, :] - m[..., 1, :]).mean(axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output, e.g. results/stage3_hate/uae_full.csv")
    ap.add_argument("--out-prefix", default=None, help="Defaults to results/stage4_analysis/<corpus>.")
    ap.add_argument("--timeline", default=None)
    ap.add_argument("--min-accounts", type=int, default=10, help="Attacking accounts; also the minimum matched size.")
    ap.add_argument("--min-hits", type=int, default=30, help="Attacks a community needs to be tested.")
    ap.add_argument("--n-draws", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--placebo", action="store_true",
                    help="Matched control accounts in place of each community, removed from the control; "
                         "suffix _placebo. The p-values should be uniform.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = Path(args.input).stem
    d = drop_low_coverage(load(args.input), args.timeline or f"datasets/{base}_posts.csv")
    hits = explode_groups(d[d["hit"]])
    hits["day"] = pd.to_datetime(hits["created"], errors="coerce", format="mixed").dt.normalize()
    hits = hits.dropna(subset=["day"])
    groups = sorted(hits["g"].unique())
    control = hits[hits["isControl"]]

    rows = []
    for comm, h in hits[~hits["isControl"]].dropna(subset=["community"]).groupby("community"):
        name = f"c{int(comm)}"
        if h["user"].nunique() < args.min_accounts or len(h) < args.min_hits:
            continue
        rng = np.random.default_rng(args.seed * 100_000 + int(comm))      # one seed per community
        cb, sb = accounts(control, groups)
        ca, sa = accounts(h, groups)
        if args.placebo:
            # Control accounts with the community's strata take its place and leave the control.
            pick = np.concatenate([rng.choice(np.flatnonzero(sb == s), min((sa == s).sum(), (sb == s).sum()),
                                              replace=False) for s in np.unique(sa)])
            keep = np.setdiff1d(np.arange(len(cb)), pick)
            ca, sa, cb, sb = cb[pick], sb[pick], cb[keep], sb[keep]
        k = matched_size(sa, sb)
        r = {"community": name, "attackers": len(ca), "attacks": int(ca.sum()),
             "control_attackers": len(cb), "matched_accounts": k,
             "matched_share": k / len(ca), "top_group": groups[int(np.argmax(ca.sum(axis=0)))]}
        if k < args.min_accounts:
            rows.append({**r, "status": "too few matched control accounts"})
            continue
        obs, null = test(ca, sa, cb, sb, args.n_draws, args.n_perm, rng)
        oc, om = concentration(obs)
        r.update({"status": "tested", "concentration_coord": oc[0].mean(), "concentration_control": oc[1].mean(),
                  "maximin_coord": om[0].mean(), "maximin_control": om[1].mean()})
        do, dm = difference(obs)
        dn, dmn = difference(null)
        # One-sided, coordinated more concentrated; p_less the other direction: a community can be MORE diverse.
        r.update({"diff": do, "null_sd": dn.std(), "p": ((dn >= do).sum() + 1) / (len(dn) + 1),
                  "p_less": ((dn <= do).sum() + 1) / (len(dn) + 1), "diff_maximin": dm,
                  "p_maximin": ((dmn >= dm).sum() + 1) / (len(dmn) + 1)})
        rows.append(r)
        print(f"  {name}: {k} matched accounts, diff {r['diff']:+.3f}, p {r['p']:.4f}", flush=True)

    t = pd.DataFrame(rows)
    ok = t["status"].eq("tested") if len(t) else pd.Series(dtype=bool)
    if ok.any():
        for p_col in ("p", "p_less", "p_maximin"):        # BH across communities
            t.loc[ok, "q" + p_col[1:]] = benjamini_hochberg(t.loc[ok, p_col].to_numpy())
    out = Path(args.out_prefix or f"results/stage4_analysis/{base}")
    csv = out.parent / "fairness" / "csv" / f"{out.name}_concentration_vs_control{'_placebo' if args.placebo else ''}.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(csv, index=False)
    pd.set_option("display.width", 250)
    cols = ["community", "attackers", "matched_accounts", "top_group", "concentration_coord",
            "concentration_control", "diff", "q", "q_less", "diff_maximin", "q_maximin", "status"]
    print(t[[c for c in cols if c in t]].round(3).to_string(index=False) + f"\n-> {csv}")


if __name__ == "__main__":
    main()

"""Test whether, within a unit, group A is attacked more than group B beyond the recall gap of the two classifiers.
Usage: python stage4_analysis/method/fairness/target_pairs.py --input results/stage3_hate/uae_full.csv
"""
from __future__ import annotations

import argparse
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import drop_low_coverage, explode_groups, load  # noqa: E402

# The end-to-end row of chain_fairness.csv (its label keeps the old numbering of the stages).
STEP = "pipeline: hate against g reaches stage 4 as hate against g?"
# Benchmarks with our definition of hate (three classes, hate apart from offensive); MHS, broader, is
# reported beside them and does not set the verdict.
OURS = ("HateXplain test", "MLMA French")
BROAD = "Measuring Hate Speech"


def recall_factors(recall_csv: str, min_positives: int) -> pd.DataFrame:
    """Compute, per ordered pair of groups (A, B), recall_A / recall_B of the chain on each benchmark with enough
    positives for both: an observed ratio A/B can come from the classifiers up to that factor.

    :param recall_csv: [str] Output of chain_fairness.py.
    :param min_positives: [int] Hateful posts a group needs on a benchmark.
    :return: [pd.DataFrame] Factor per benchmark, the largest on our definition of hate, and whether the
        classifiers favour B on every benchmark.
    """
    r = pd.read_csv(recall_csv)
    r = r[r["step"].eq(STEP) & r["positives"].ge(min_positives)]
    rows = []
    for b, g in r.groupby("benchmark"):
        t = g.set_index("group")["tpr"]
        for a, c in permutations(t.index, 2):
            rows.append({"benchmark": b, "A": a, "B": c, "factor": t[a] / t[c] if t[c] > 0 else np.inf})
    f = pd.DataFrame(rows).pivot_table(index=["A", "B"], columns="benchmark", values="factor")
    ours = f[[b for b in OURS if b in f]]
    f["instrument_factor"] = ours.max(axis=1).clip(lower=1.0)      # never below 1: equal recall at best
    f["instrument_favours_B_everywhere"] = (ours.fillna(np.inf) <= 1).all(axis=1) & ours.notna().any(axis=1)
    return f.rename(columns={b: f"factor_{b}" for b in r["benchmark"].unique()})


def units(hits: pd.DataFrame, min_accounts: int, min_hits: int):
    """Yield the control, the coordinated side and every community past the guards, with their attacks.

    :param hits: [pd.DataFrame] Attacks, one row per post and group.
    :param min_accounts: [int] Attacking accounts a community needs.
    :param min_hits: [int] Attacks a community needs.
    :return: [Iterator] (name, attacks) of each unit.
    """
    co = hits[~hits["isControl"]]
    yield "control", hits[hits["isControl"]]
    yield "coordinated", co
    for c, h in co.dropna(subset=["community"]).groupby("community"):
        if h["user"].nunique() >= min_accounts and len(h) >= min_hits:
            yield f"c{int(c)}", h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output, e.g. results/stage3_hate/uae_full.csv")
    ap.add_argument("--out-prefix", default=None, help="Defaults to results/stage4_analysis/<corpus>.")
    ap.add_argument("--timeline", default=None)
    ap.add_argument("--recall-csv", default="results/classification_fairness/chain_fairness.csv")
    ap.add_argument("--min-positives", type=int, default=10, help="As chain_fairness.py.")
    ap.add_argument("--min-accounts", type=int, default=10, help="Attacking accounts, project-wide guard.")
    ap.add_argument("--min-hits", type=int, default=30, help="Attacks a unit needs to be tested.")
    ap.add_argument("--min-pair", type=int, default=10, help="Attacks on A and B together.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = Path(args.input).stem
    d = drop_low_coverage(load(args.input), args.timeline or f"datasets/{base}_posts.csv")
    hits = explode_groups(d[d["hit"]])
    groups = sorted(hits["g"].unique())
    fac = recall_factors(args.recall_csv, args.min_positives)
    rng = np.random.default_rng(args.seed)

    rows = []
    for name, h in units(hits, args.min_accounts, args.min_hits):
        m = h.groupby(["user", "g"]).size().unstack(fill_value=0).reindex(columns=groups, fill_value=0)
        x = m.to_numpy(float)
        n = x.sum(axis=0)
        # Accounts resampled with replacement: posts are nested in accounts, as in every stage-4 test.
        # A claim holds when the lower bound of the ratio exceeds the instrument factor.
        w = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=args.n_boot)
        boot = w @ x
        for i, j in permutations(range(len(groups)), 2):
            if n[i] <= n[j] or n[i] + n[j] < args.min_pair:
                continue                                    # each pair once, the larger group as A
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio_lo = np.quantile(np.where(boot[:, j] > 0, boot[:, i] / boot[:, j], np.inf), 0.025)
            a, b = groups[i], groups[j]
            f = fac.loc[(a, b)] if (a, b) in fac.index else pd.Series(dtype=float)
            bound = f.get("instrument_factor", np.nan)
            if np.isnan(bound):
                verdict = "no recall measured for this pair"
            elif ratio_lo > bound:
                verdict = "holds" + (" (instrument favours B)" if f.get("instrument_favours_B_everywhere") else "")
            elif ratio_lo > 1:
                verdict = "beyond chance, within instrument error"
            else:
                verdict = "not distinguishable"
            rows.append({"unit": name, "A": a, "B": b, "attacks_A": int(n[i]), "attacks_B": int(n[j]),
                         "ratio": n[i] / n[j] if n[j] else np.inf, "ratio_lo": ratio_lo,
                         "instrument_factor": bound, **{k: v for k, v in f.items() if k.startswith("factor_")},
                         "verdict": verdict})
    t = pd.DataFrame(rows)
    out = Path(args.out_prefix or f"results/stage4_analysis/{base}")
    csv = out.parent / "fairness" / "csv" / f"{out.name}_target_pairs.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(csv, index=False)
    pd.set_option("display.width", 220)
    # The claim a reader makes first: the most attacked group against the second.
    first = t[t["attacks_A"].eq(t.groupby("unit")["attacks_A"].transform("max"))]
    top = first.loc[first.groupby("unit", sort=False)["attacks_B"].idxmax()]
    print(top[["unit", "A", "B", "attacks_A", "attacks_B", "ratio", "ratio_lo", "instrument_factor", "verdict"]]
          .round(2).to_string(index=False))
    print(t["verdict"].value_counts().to_string() + f"\n-> {csv}")


if __name__ == "__main__":
    main()

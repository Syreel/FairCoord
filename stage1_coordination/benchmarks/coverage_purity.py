"""Measure the coverage of the coordinated accounts and the purity of the communities.
Usage: python stage1_coordination/benchmarks/coverage_purity.py   (results/stage1_coordination + results/tables)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# LaTeX macro of each operation, in the order of the coverage table.
MACRO = {"uae": r"\uae", "ecuador": r"\ecuador", "iran1": r"\iran", "venezuela1": r"\venezuela"}


def entropy(c: np.ndarray) -> float:
    """Compute the Shannon entropy of a vector of counts.

    :param c: [np.ndarray] Counts.
    :return: [float] Entropy in nats.
    """
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum())


def homogeneity(comm: pd.Series, y: pd.Series) -> float:
    """Compute the homogeneity of the communities with respect to the label, 1 - H(label | community) / H(label).

    :param comm: [pd.Series] Community of each account.
    :param y: [pd.Series] Label of each account.
    :return: [float] Homogeneity, NaN when the label does not vary.
    """
    tab = pd.crosstab(comm, y).to_numpy(dtype=float)
    n = tab.sum()
    h = entropy(tab.sum(0))
    return 1 - sum(r.sum() / n * entropy(r) for r in tab) / h if h else np.nan


def majority(acc: pd.DataFrame, min_accounts: int) -> pd.Series:
    """Call an account coordinated when its community is mostly coordinated and has at least min_accounts accounts.

    :param acc: [pd.DataFrame] Accounts, with their community and label y.
    :param min_accounts: [int] Smallest community whose label counts.
    :return: [pd.Series] True for the accounts called coordinated.
    """
    com, y = acc["community"], acc["y"]
    return com.map(y.groupby(com).mean()).gt(0.5) & com.map(com.value_counts()).ge(min_accounts)


def prf(pred: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    """Compute precision, recall and F1 of a prediction.

    :param pred: [pd.Series] Predicted labels, True for coordinated.
    :param y: [pd.Series] True labels.
    :return: [tuple] Precision, recall and F1.
    """
    tp = int((pred & y).sum())
    prec, rec = tp / max(int(pred.sum()), 1), tp / max(int(y.sum()), 1)
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--posts", default="datasets/{corpus}_full_posts.csv")
    ap.add_argument("--min-accounts", type=int, default=10)
    ap.add_argument("--out", default="results/stage1_coordination/coverage_purity.csv")
    ap.add_argument("--tex", default="results/tables/stage1_coverage_purity.tex")
    args = ap.parse_args()

    rows = []
    for corpus in MACRO:
        d = pd.read_csv(args.posts.format(corpus=corpus), usecols=["user", "isControl", "community"],
                        dtype={"isControl": bool}, low_memory=False)
        acc = d.groupby("user").agg(isControl=("isControl", "first"), community=("community", "first"))
        acc["y"] = ~acc["isControl"]                                  # True: labelled coordinated in the archive
        net = acc[acc["community"].notna()]                           # nodes of the network
        coverage = float(net["y"].sum() / acc["y"].sum())

        # Purity: the same rule, over the network accounts only.
        prec, rec, f1 = prf(majority(net, args.min_accounts), net["y"])
        p = float(net["y"].mean())
        # Variant without the size guard: every community of any size takes its majority label.
        prec1, rec1, f11 = prf(majority(net, 1), net["y"])
        rows.append({
            "operation": corpus, "accounts": len(acc), "coordinated": int(acc["y"].sum()),
            "network_accounts": len(net), "network_coordinated": int(net["y"].sum()),
            "network_control": int((~net["y"]).sum()), "communities": int(net["community"].nunique()),
            "coverage": coverage,
            "precision": prec, "recall": rec, "f1": f1,
            "network_coordinated_share": p, "baseline_f1": 2 * p / (1 + p),
            "homogeneity": homogeneity(net["community"], net["y"]),
            "precision_any_size": prec1, "recall_any_size": rec1, "f1_any_size": f11})

    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    print(t.round(3).T.to_string(header=False))

    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"& & \multicolumn{3}{c}{\textbf{majority label}} & \\", r"\cmidrule(lr){3-5}",
             r"\textbf{IO} & \textbf{coverage} & \textbf{precision} & \textbf{recall} & \textbf{f1-score} & "
             r"\textbf{baseline} \\", r"\midrule"]
    lines += [f"{MACRO[r.operation]} & {r.coverage:.3f} & {r.precision:.3f} & {r.recall:.3f} & {r.f1:.3f} & "
              f"{r.baseline_f1:.2f} \\\\" for r in t.itertuples()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(args.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.tex).write_text("\n".join(lines) + "\n")
    print(f"\n-> {args.out}\n-> {args.tex}")


if __name__ == "__main__":
    main()

"""Recompute the end-to-end TPR per group and its parity at other stage-3 thresholds and counting offensive posts too.
Usage: python classification_fairness/chain_sensitivity.py   (after chain_fairness.py; two csv in --out-dir)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# chain_fairness first: it puts the stage folders on the import path.
from chain_fairness import BENCHMARKS, eligible_groups, group_rates, load_chain_predictions, parity, prediction_path
from ensemble_model import hate_thresholds

SWEPT = ("Measuring Hate Speech", "HateXplain test", "MLMA French")
GRID = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]


def threshold_sweep(pred_dir: str, hate_dir: str) -> pd.DataFrame:
    """Recompute the end-to-end TPR of each group and the parity over a grid of stage-3 thresholds.

    :param pred_dir: [str] Folder of the per-post scores of chain_fairness.py.
    :param hate_dir: [str] Stage-3 model or ensemble folder that gave the scores.
    :return: [pd.DataFrame] One row per benchmark and threshold, the one in use included.
    """
    in_use = hate_thresholds(hate_dir)
    rows = []
    for bench in SWEPT:
        lang = BENCHMARKS[bench]
        d = load_chain_predictions(pred_dir, bench, hate_dir)
        groups = eligible_groups(d)
        for t in sorted(set(GRID) | {in_use[lang]}):
            tpr, fpr = group_rates(d, d["p_hate"] >= t, groups)
            par, worst, best = parity(tpr)
            rows.append({"benchmark": bench, "language": lang, "threshold": t, "in_use": t == in_use[lang],
                         "parity": par, "worst_group": worst, "best_group": best,
                         "false_alarms_max": np.nanmax(list(fpr.values())),
                         **{f"tpr_{g}": v for g, v in tpr.items()}})
    return pd.DataFrame(rows)


def offensive_rule(pred_dir: str, hate_dir: str) -> pd.DataFrame:
    """Recompute the end-to-end parity on Measuring Hate Speech counting a post when it is hate or offensive.

    :param pred_dir: [str] Folder of the per-post scores of chain_fairness.py.
    :param hate_dir: [str] Stage-3 model or ensemble folder that gave the scores.
    :return: [pd.DataFrame] One row per rule: the one in use, and hate or offensive.
    """
    name = "Measuring Hate Speech"
    lang = BENCHMARKS[name]
    d = load_chain_predictions(pred_dir, name, hate_dir)
    p_off = pd.read_parquet(prediction_path(pred_dir, name), columns=["p_offensive"])["p_offensive"].to_numpy()
    hate_flag = d["p_hate"].to_numpy() >= hate_thresholds(hate_dir)[lang]
    off_flag = p_off >= hate_thresholds(hate_dir, "offensive_thresholds")[lang]
    groups = eligible_groups(d)
    rows = []
    for rule, flag in (("hate (in use)", hate_flag), ("hate or offensive", hate_flag | off_flag)):
        tpr, fpr = group_rates(d, flag, groups)
        par, worst, _ = parity(tpr)
        par_nw, worst_nw, _ = parity({g: v for g, v in tpr.items() if g != "women"})
        rows.append({"rule": rule, "parity": par, "worst_group": worst,
                     "parity_without_women": par_nw, "worst_without_women": worst_nw,
                     "false_alarms_max": np.nanmax(list(fpr.values())),
                     **{f"tpr_{g}": v for g, v in tpr.items()}, **{f"fpr_{g}": v for g, v in fpr.items()}})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", default="results/classification_fairness/chain_predictions",
                    help="Per-post scores of chain_fairness.py.")
    ap.add_argument("--hate-model", default="results/models/xlmr_hate_v5ens", help="Stage-3 model or ensemble folder.")
    ap.add_argument("--out-dir", default="results/classification_fairness")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    sweep = threshold_sweep(args.pred_dir, args.hate_model)
    sweep.to_csv(out / "chain_threshold_sweep.csv", index=False)
    print(sweep.round(3).to_string(index=False))
    rule = offensive_rule(args.pred_dir, args.hate_model)
    rule.to_csv(out / "chain_offensive_sensitivity.csv", index=False)
    print("\n" + rule.round(3).T.to_string() + f"\n-> {out}/chain_threshold_sweep.csv, chain_offensive_sensitivity.csv")


if __name__ == "__main__":
    main()

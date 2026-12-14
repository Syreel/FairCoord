"""Measure equalized odds per group on every benchmark for target detection, hate detection and the chain.
Usage: python classification_fairness/fairness_matrix.py   (after chain_fairness.py, whose scores it reads)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from chain_fairness import BENCHMARKS, MIN_POSITIVES, STEPS, auc, load_chain_predictions, point_table

LEVELS = {STEPS[0]: "stage 2 (target)", STEPS[1]: "stage 3 (hate)", STEPS[2]: "chain"}
# Whether each benchmark entered the training of (target model, hate model). HateXplain test is held out from both,
# but its split was already spent once on the target model.
IN_TRAINING = {"HateXplain test": (False, False), "Measuring Hate Speech": (False, False),
               "MLMA French": (False, False), "MLMA Arabic": (False, True),
               "HateCheck English": (False, False), "MHC Spanish": (True, False),
               "MHC Arabic": (True, False), "MHC French": (True, False)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", default="results/classification_fairness/chain_predictions",
                    help="Per-post scores saved by chain_fairness.py.")
    ap.add_argument("--hate-model", default="results/models/xlmr_hate_v5ens", help="Stage-3 model or ensemble folder.")
    ap.add_argument("--min-positives", type=int, default=MIN_POSITIVES)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/classification_fairness/fairness_matrix.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows, cells_out = [], []
    for name, lang in BENCHMARKS.items():
        df = load_chain_predictions(args.pred_dir, name, args.hate_model, keep_scores=True)
        t, boot = point_table(df, name, lang, LEVELS, args.n_boot, rng)
        t["level"] = t["step"].map(LEVELS)
        # The chain is a decision, not a score: no AUC.
        t["auc"] = [auc(df[f"p_{g}"].to_numpy(), df[f"true_{g}"].to_numpy()) if step == STEPS[0]
                    else auc(df["p_hate"].to_numpy()[df[f"true_{g}"].to_numpy()],
                             df["hate"].to_numpy()[df[f"true_{g}"].to_numpy()]) if step == STEPS[1]
                    else np.nan for g, step in zip(t["group"], t["step"])]
        rows.append(t[["benchmark", "language", "level", "group", "positives", "negatives", "tpr", "tpr_lo",
                       "tpr_hi", "fpr", "auc"]])
        target_in, hate_in = IN_TRAINING[name]
        for step, level in LEVELS.items():
            at_level = t[t["level"] == level]
            ok = at_level[at_level["positives"] >= args.min_positives]
            seen = {STEPS[0]: target_in, STEPS[1]: hate_in, STEPS[2]: target_in or hate_in}[step]
            c = {"benchmark": name, "language": lang, "level": level, "in_training": seen,
                 "groups": len(ok), "groups_below_min": ", ".join(at_level[at_level["positives"] < args.min_positives]["group"])}
            if len(ok) >= 2:
                with np.errstate(invalid="ignore", divide="ignore"):
                    rb = np.nanmin(boot[:, ok.index], 1) / np.nanmax(boot[:, ok.index], 1)
                fmin, fmax = ok["fpr"].min(), ok["fpr"].max()
                c.update({"tpr_min": ok["tpr"].min(), "tpr_max": ok["tpr"].max(),
                          "worst_group": ok.loc[ok["tpr"].idxmin(), "group"],
                          "parity": ok["tpr"].min() / ok["tpr"].max(),
                          "parity_lo": np.nanpercentile(rb, 2.5), "parity_hi": np.nanpercentile(rb, 97.5),
                          "fpr_min": fmin, "fpr_max": fmax, "fpr_ratio": fmax / fmin if fmin > 0 else np.inf,
                          "fpr_max_group": ok.loc[ok["fpr"].idxmax(), "group"],
                          "auc_min": ok["auc"].min(),
                          "auc_min_group": ok.loc[ok["auc"].idxmin(), "group"] if ok["auc"].notna().any() else ""})
            cells_out.append(c)
        groups = list(dict.fromkeys(t["group"]))
        print(f"{name}: {len(df):,} posts, {int(df['hate'].sum()):,} hateful, groups {groups}")

    t, c = pd.concat(rows, ignore_index=True), pd.DataFrame(cells_out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out.replace(".csv", "_groups.csv"), index=False)
    c.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print("\n" + c.round(3).to_string(index=False))
    print(f"\n-> {args.out}, _groups.csv")


if __name__ == "__main__":
    main()

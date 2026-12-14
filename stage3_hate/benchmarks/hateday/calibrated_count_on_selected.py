"""Count flagged and truly hateful held-out HateDay posts among those stage 2 selects, with bootstrap intervals.
Usage: python stage3_hate/benchmarks/hateday/calibrated_count_on_selected.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "stage2_targets/method"))
sys.path.insert(0, str(ROOT / "stage3_hate/method"))
from calibrate_thresholds import calibrated_threshold  # noqa: E402
from target_model import GROUPS, MODEL_BY_LANG, load_thresholds, predict, prob_column  # noqa: E402


def counts(y: np.ndarray, flag: np.ndarray) -> dict:
    """Count true and flagged posts and the rates they give.

    :param y: [np.ndarray] Boolean truth.
    :param flag: [np.ndarray] Boolean decisions.
    :return: [dict] Posts, true hate, flagged, true positives, prevalence, flagged over true, recall, precision and
        false positive rate.
    """
    tp = int((y & flag).sum())
    return {"posts": len(y), "true_hate": int(y.sum()), "flagged": int(flag.sum()), "true_positives": tp,
            "prevalence": y.mean(), "flagged_over_true": flag.sum() / max(y.sum(), 1),
            "recall": tp / max(y.sum(), 1), "precision": tp / max(flag.sum(), 1),
            "false_positive_rate": int((flag & ~y).sum()) / max(int((~y).sum()), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", default="results/stage3_hate/cross_validation/hateday_oof_scores.parquet")
    ap.add_argument("--hateday", default="resources/hateday/hateday.parquet")
    ap.add_argument("--hate-thresholds", default="results/models/xlmr_hate_v5ens/thresholds.json",
                    help="thresholds.json of the ensemble: its member thresholds go with out-of-fold scores.")
    ap.add_argument("--languages", nargs="+", default=["en", "es", "ar", "fr"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--scores-out", default="results/stage3_hate/cross_validation/hateday_oof_target_selection.csv")
    ap.add_argument("--out", default="results/stage3_hate/cross_validation/calibrated_count_on_selected.csv")
    args = ap.parse_args()

    held = pd.read_parquet(args.heldout)
    text = pd.read_parquet(args.hateday, columns=["tweet_id", "text"]).drop_duplicates("tweet_id")
    held = held.merge(text, on="tweet_id", how="left")
    hate_thr = json.load(open(args.hate_thresholds))["member_thresholds"]
    rng = np.random.default_rng(args.seed)

    rows, scored = [], []
    for lang in args.languages:
        g = held[held["lang_country_hateday"] == lang].reset_index(drop=True)
        model_dir = f"results/models/{MODEL_BY_LANG[lang]}"
        target_thr = np.array([load_thresholds(model_dir)[x] for x in GROUPS])
        # Sigmoid in numpy on the logits, as the scores on disk were computed.
        p_target = 1 / (1 + np.exp(-predict(g["text"].astype(str).tolist(), model_dir, args.batch_size,
                                             output="logits")))
        # Selected exactly as in the pipeline: any of the eight groups at its model's threshold.
        selected = (p_target >= target_thr).any(axis=1)
        y = (g["class_clean"] == 2).to_numpy()
        flag = (g["p_hate"] >= hate_thr[lang]).to_numpy()
        part = g[["tweet_id", "lang_country_hateday", "class_clean", "p_hate"]].copy()
        for j, x in enumerate(GROUPS):
            part[prob_column(x)] = p_target[:, j].astype(np.float32)
        part["selected"] = selected
        scored.append(part)

        for subset, m in (("all posts", np.ones(len(g), bool)), ("selected by stage 2", selected),
                          ("not selected", ~selected)):
            r = {"language": lang, "subset": subset, **counts(y[m], flag[m])}
            if subset == "selected by stage 2":
                # Bootstrap over posts for the ratio flagged / truly hateful on the selected subset.
                idx = np.flatnonzero(m)
                boot = []
                for _ in range(args.n_boot):
                    b = rng.choice(idx, size=len(idx), replace=True)
                    boot.append(flag[b].sum() / max(y[b].sum(), 1))
                r["ratio_lo"], r["ratio_hi"] = np.percentile(boot, [2.5, 97.5])
                # The threshold that would give the calibrated count on the selected posts themselves.
                r["threshold_calibrated_on_selected"] = calibrated_threshold(g.loc[m, "p_hate"], y[m]) \
                    if y[m].any() else np.nan
            r["threshold_in_use"] = hate_thr[lang]
            rows.append(r)
        s = rows[-2]
        print(f"{lang}: selected {s['posts']} of {len(g)} posts ({s['posts'] / len(g):.1%}), "
              f"{s['true_hate']} of {int(y.sum())} hateful posts; flagged/true on selected "
              f"{s['flagged_over_true']:.2f} [{s['ratio_lo']:.2f}, {s['ratio_hi']:.2f}]")

    Path(args.scores_out).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(scored).to_csv(args.scores_out, index=False)
    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print("\n" + t.round(4).to_string(index=False) + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

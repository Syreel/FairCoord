"""Compute the out-of-fold AP and calibrated thresholds of the HateDay cross-validation, with bootstrap intervals.
Usage: python stage3_hate/benchmarks/hateday/cross_validation_evaluate.py
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage3_hate/method"))
from calibrate_thresholds import calibrated_threshold as calibrated  # noqa: E402
from finetune_xlmr_hate import ap_auc  # noqa: E402

LANGS = ["en", "es", "ar", "fr"]
# Published average precision (%) on HateDay's random sample, per partition, of models never trained on HateDay.
PUBLISHED = {
    "ar": {"Llama 3.1 8B": 1.2, "Aya 23 8B": 2.0, "best open source": 5.8, "Perspective": 10.2},
    "en": {"Llama 3.1 8B": 4.6, "Aya 23 8B": 3.5, "best open source": 9.0, "Perspective": 10.1},
    "fr": {"Llama 3.1 8B": 7.3, "Aya 23 8B": 5.3, "best open source": 16.0, "Perspective": 37.7},
    "es": {"Llama 3.1 8B": 7.2, "Aya 23 8B": 7.6, "best open source": 11.6, "Perspective": 34.1},
    "US": {"Llama 3.1 8B": 4.9, "Aya 23 8B": 4.7, "best open source": 9.8, "Perspective": 12.3},
    "india": {"Llama 3.1 8B": 13.4, "Aya 23 8B": 10.4, "best open source": 7.8, "Perspective": 42.9},
    "nigeria": {"Llama 3.1 8B": 2.6, "Aya 23 8B": 1.6, "best open source": 30.9, "Perspective": 8.6},
    "kenya": {"Llama 3.1 8B": 1.5, "Aya 23 8B": 0.8, "Perspective": 9.1},
}


def boot_interval(p: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """Compute the 95% bootstrap interval of the calibrated threshold, resampling tweets.

    :param p: [np.ndarray] Scores.
    :param y: [np.ndarray] Boolean truth.
    :param n_boot: [int] Bootstrap samples.
    :param rng: [np.random.Generator] Random generator.
    :return: [tuple] Lower and upper bound.
    """
    b = [calibrated(p[i], y[i]) for i in (rng.integers(0, len(p), len(p)) for _ in range(n_boot))]
    return tuple(np.percentile(b, [2.5, 97.5]))


def heldout(args) -> None:
    """Pool the out-of-fold scores and write their AP per partition and their calibrated thresholds per language.

    :param args: [argparse.Namespace] Command-line arguments (work_dir, n_boot, out_prefix).
    """
    work = Path(args.work_dir)
    oof = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(work / "fold*/heldout_scores.parquet")))])
    folds = sorted(oof["fold"].unique())
    oof.to_parquet(work / "hateday_oof_scores.parquet", index=False)
    print(f"out-of-fold scores: {len(oof):,} tweets from folds {folds}, {int((oof.class_clean == 2).sum())} hateful")

    rows, thr_rows = [], []
    for part in sorted(oof["lang_country_hateday"].unique()) + ["all"]:
        g = oof if part == "all" else oof[oof["lang_country_hateday"] == part]
        y = (g["class_clean"] == 2).to_numpy()
        ap, auc = ap_auc(y.astype(int), g["p_hate"].to_numpy())
        r = {"partition": part, "tweets": len(g), "hateful": int(y.sum()), "ap_oof": 100 * ap, "auc_oof": auc}
        r.update({f"published {k}": v for k, v in PUBLISHED.get(part, {}).items()})
        rows.append(r)
        if part in LANGS:
            per_fold = [calibrated(f["p_hate"].to_numpy(), (f["class_clean"] == 2).to_numpy())
                        for _, f in g.groupby("fold")]
            t = calibrated(g["p_hate"].to_numpy(), y)
            flag = g["p_hate"].to_numpy() >= t
            lo, hi = boot_interval(g["p_hate"].to_numpy(), y, args.n_boot,
                                   np.random.default_rng([0, LANGS.index(part)]))  # one generator per language
            thr_rows.append({"language": part, "hateful": int(y.sum()), "threshold_oof": t,
                             "oof_lo": lo, "oof_hi": hi,
                             # One fold has a fifth of the hate (9-25 posts): descriptive only.
                             "fold_min": min(per_fold), "fold_max": max(per_fold),
                             "precision_at_threshold": float(y[flag].mean())})
    ap_t, thr_t = pd.DataFrame(rows), pd.DataFrame(thr_rows)
    out = Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    ap_t.to_csv(f"{out}_ap.csv", index=False)
    thr_t.to_csv(f"{out}_thresholds.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + ap_t.round(3).to_string(index=False))
    print("\n" + thr_t.round(4).to_string(index=False) + f"\n-> {out}_ap.csv, {out}_thresholds.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default="results/stage3_hate/cross_validation")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-prefix", default="results/stage3_hate/benchmarks/cv")
    args = ap.parse_args()
    heldout(args)


if __name__ == "__main__":
    main()

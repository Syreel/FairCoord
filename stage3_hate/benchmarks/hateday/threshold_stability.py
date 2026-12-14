"""Calibrate the hate thresholds on random halves of the held-out scores and check the count on the other half.
Usage: python stage3_hate/benchmarks/hateday/threshold_stability.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage3_hate/method"))
from calibrate_thresholds import calibrated_threshold  # noqa: E402

LANGS = ("en", "es", "ar", "fr")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", default="results/stage3_hate/cross_validation/hateday_oof_scores.parquet")
    ap.add_argument("--thresholds", default="results/models/xlmr_hate_v5ens/thresholds.json",
                    help="thresholds.json of the ensemble: its member thresholds go with out-of-fold scores.")
    ap.add_argument("--n-splits", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stage3_hate/benchmarks/threshold_stability.csv")
    args = ap.parse_args()

    te = pd.read_parquet(args.heldout)
    now = json.load(open(args.thresholds))["member_thresholds"]
    rng = np.random.default_rng(args.seed)

    rows = []
    for lang in LANGS:
        g = te[te["lang_country_hateday"] == lang]
        p, y = g["p_hate"].to_numpy(), (g["class_clean"] == 2).to_numpy()
        half_thr, out_of_sample = [], []
        for _ in range(args.n_splits):
            m = rng.random(len(g)) < 0.5
            t = calibrated_threshold(p[m], y[m]) if m.any() else np.nan
            half_thr.append(t)
            # Calibrated on one side, does the count still match on the other?
            flagged, true = int((p[~m] >= t).sum()), int(y[~m].sum())
            out_of_sample.append(flagged / true if true else np.nan)
        rows.append({"language": lang, "threshold_now": now[lang], "posts": len(g),
                     "true_hate": int(y.sum()),
                     "threshold_half_median": float(np.median(half_thr)),
                     "threshold_half_p5": float(np.quantile(half_thr, 0.05)),
                     "threshold_half_p95": float(np.quantile(half_thr, 0.95)),
                     "flagged_over_true_out_of_sample_median": float(np.nanmedian(out_of_sample)),
                     "flagged_over_true_p5": float(np.nanquantile(out_of_sample, 0.05)),
                     "flagged_over_true_p95": float(np.nanquantile(out_of_sample, 0.95))})
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

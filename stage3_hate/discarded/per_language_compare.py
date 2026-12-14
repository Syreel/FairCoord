"""Compare one stage-3 model per language with the multilingual ensemble members on the same out-of-fold tweets.
Usage: python stage3_hate/discarded/per_language_compare.py --work-dir results/stage3_hate/discarded/per_language
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage3_hate/method"))
from finetune_xlmr_hate import ap_auc  # noqa: E402


def average_precision_score(y: np.ndarray, s: np.ndarray) -> float:
    """Compute the average precision of scores.

    :param y: [np.ndarray] 0/1 truth.
    :param s: [np.ndarray] Scores.
    :return: [float] Average precision.
    """
    return ap_auc(y, s)[0]


def roc_auc_score(y: np.ndarray, s: np.ndarray) -> float:
    """Compute the ROC AUC of scores.

    :param y: [np.ndarray] 0/1 truth.
    :param s: [np.ndarray] Scores.
    :return: [float] AUC.
    """
    return ap_auc(y, s)[1]


def oof(pattern: str) -> pd.DataFrame:
    """Read the out-of-fold scores of five fold models.

    :param pattern: [str] Glob of the five held-out score files.
    :return: [pd.DataFrame] One row per tweet.
    """
    files = sorted(glob.glob(pattern))
    if len(files) != 5:
        raise SystemExit(f"expected 5 fold files for {pattern}, found {len(files)}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def precision_at_count(y: np.ndarray, s: np.ndarray) -> float:
    """Compute the precision when the model flags as many tweets as are hateful (equal to recall by construction).

    :param y: [np.ndarray] 0/1 truth.
    :param s: [np.ndarray] Scores.
    :return: [float] Precision.
    """
    k = int(y.sum())
    return float(y[np.argsort(-s)[:k]].mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default="results/stage3_hate/discarded/per_language")
    ap.add_argument("--ensemble-dir", default="results/stage3_hate/ensemble",
                    help="Out-of-fold scores of the five ensemble members.")
    ap.add_argument("--languages", nargs="+", default=["en", "es", "ar", "fr"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stage3_hate/discarded/per_language.csv")
    args = ap.parse_args()

    multi = oof(f"{args.ensemble_dir}/fold*/heldout_scores.parquet")
    rng = np.random.default_rng(args.seed)
    rows = []
    for lang in args.languages:
        one = oof(f"{args.work_dir}/{lang}/fold*/heldout_scores.parquet")
        # The partition of the language, as in the thresholds and the out-of-fold AP of the ensemble.
        # Joined on the set as well: the same tweet can belong to two sets (en and US, for instance).
        key = ["tweet_id", "lang_country_hateday"]
        m = (multi[multi.lang_country_hateday == lang][key + ["class_clean", "p_hate", "fold"]]
             .merge(one[key + ["p_hate", "fold"]], on=key, suffixes=("_multi", "_one")))
        if not (m.fold_multi == m.fold_one).all():
            raise SystemExit(f"{lang}: a tweet is held out in different folds by the two models")
        y = (m.class_clean == 2).to_numpy().astype(int)
        sm, so = m.p_hate_multi.to_numpy(), m.p_hate_one.to_numpy()
        diff = []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() == 0:
                continue
            diff.append(average_precision_score(y[i], so[i]) - average_precision_score(y[i], sm[i]))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"language": lang, "tweets": len(y), "hateful": int(y.sum()),
                     "ap_multilingual": 100 * average_precision_score(y, sm),
                     "ap_per_language": 100 * average_precision_score(y, so),
                     "ap_diff": 100 * (average_precision_score(y, so) - average_precision_score(y, sm)),
                     "ap_diff_lo": 100 * lo, "ap_diff_hi": 100 * hi,
                     "auc_multilingual": roc_auc_score(y, sm), "auc_per_language": roc_auc_score(y, so),
                     "precision_at_count_multilingual": precision_at_count(y, sm),
                     "precision_at_count_per_language": precision_at_count(y, so)})
    r = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(args.out, index=False)
    print(r.round(3).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

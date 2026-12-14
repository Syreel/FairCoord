"""Build the stage-3 ensemble of the five fold models and write one hate decision per post of each operation.
Usage: python stage3_hate/method/build_ensemble.py   (after the fold models of stage3_hate/method/run_stage3.sh)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402
from calibrate_thresholds import EXCLUDED, calibrate, flag  # noqa: E402

FOLDS = range(5)
LANGS = ("en", "es", "ar", "fr")


def pooled_oof(work: Path) -> pd.DataFrame:
    """Pool the out-of-fold scores of the fold models.

    :param work: [Path] Folder with one fold<k> subfolder per fold model.
    :return: [pd.DataFrame] Out-of-fold scores of every fold.
    """
    return pd.concat([pd.read_parquet(work / f"fold{k}" / "heldout_scores.parquet") for k in FOLDS])


def compare_with_earlier(oof: pd.DataFrame, earlier: Path) -> pd.DataFrame:
    """Compare each fold's out-of-fold scores with earlier out-of-fold scores of the same tweets.

    :param oof: [pd.DataFrame] Pooled out-of-fold scores.
    :param earlier: [Path] Parquet of the earlier out-of-fold scores.
    :return: [pd.DataFrame] Pearson, Spearman and largest difference per fold.
    """
    old = pd.read_parquet(earlier)[["tweet_id", "fold", "p_hate"]]
    m = oof.merge(old, on=["tweet_id", "fold"], suffixes=("", "_earlier"))
    rows = []
    for k, g in m.groupby("fold"):
        rows.append({"fold": k, "tweets": len(g),
                     "pearson": pearsonr(g.p_hate, g.p_hate_earlier)[0],
                     "spearman": spearmanr(g.p_hate, g.p_hate_earlier)[0],
                     "max_abs_diff": (g.p_hate - g.p_hate_earlier).abs().max()})
    return pd.DataFrame(rows)


def fold_scale(oof: pd.DataFrame, thr: dict) -> pd.DataFrame:
    """Count flagged and truly hateful tweets of each fold model at the pooled thresholds.

    :param oof: [pd.DataFrame] Pooled out-of-fold scores.
    :param thr: [dict] Hate threshold of each language.
    :return: [pd.DataFrame] Per fold and language (and all), true, flagged and their ratio.
    """
    d = oof[oof.lang_country_hateday.isin(LANGS)].copy()
    d["flag"] = d.p_hate >= d.lang_country_hateday.map(thr)
    d["hate"] = d.class_clean == 2
    rows = []
    for (k, lang), g in d.groupby(["fold", "lang_country_hateday"]):
        rows.append({"fold": k, "language": lang, "true": int(g.hate.sum()), "flagged": int(g.flag.sum())})
    for k, g in d.groupby("fold"):
        rows.append({"fold": k, "language": "all", "true": int(g.hate.sum()), "flagged": int(g.flag.sum())})
    t = pd.DataFrame(rows)
    t["flagged_over_true"] = t.flagged / t.true
    return t


def top_cut(score: np.ndarray, n: float) -> float:
    """Return the score at which exactly round(n) posts are flagged (score >= cut).

    :param score: [np.ndarray] Scores.
    :param n: [float] Posts to flag.
    :return: [float] Cut, infinite when no post is to be flagged.
    """
    n = int(round(n))
    if n <= 0:
        return np.inf
    return float(np.sort(score)[::-1][min(n, len(score)) - 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default="results/stage3_hate/ensemble")
    ap.add_argument("--earlier-oof", default="results/stage3_hate/cross_validation/hateday_oof_scores.parquet",
                    help="Earlier out-of-fold scores to compare the folds with; the comparison is skipped when absent.")
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--out-dir", default="results/stage3_hate")
    ap.add_argument("--model-dir", default="results/models/xlmr_hate_v5ens",
                    help="Where the ensemble's thresholds and member list are written.")
    ap.add_argument("--metrics-prefix", default="results/stage3_hate/benchmarks/ensemble")
    args = ap.parse_args()
    work, out, mdir = Path(args.work_dir), Path(args.out_dir), Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_prefix).parent.mkdir(parents=True, exist_ok=True)

    # 1. Member thresholds, calibrated on the members' own out-of-fold scores.
    oof = pooled_oof(work)
    oof.to_parquet(work / "hateday_oof_scores.parquet", index=False)
    if Path(args.earlier_oof).exists():
        repro = compare_with_earlier(oof, Path(args.earlier_oof))
        repro.to_csv(f"{args.metrics_prefix}_reproducibility.csv", index=False)
        print("=== retrained folds against the earlier out-of-fold scores ===\n"
              + repro.round(4).to_string(index=False))
    else:
        print(f"{args.earlier_oof} not found: no comparison with earlier out-of-fold scores")
    thr, thr_off, report = calibrate(oof, "p_hate")
    scale = fold_scale(oof, thr)
    scale.to_csv(f"{args.metrics_prefix}_fold_scale.csv", index=False)
    print("\n=== member thresholds ===\n" + pd.DataFrame(report).to_string(index=False))
    print("\n=== flagged / true per fold at those thresholds ===\n"
          + scale.pivot(index="fold", columns="language", values="flagged_over_true").round(2).to_string())

    # 2. Every member on every corpus, its decisions at the member thresholds.
    frames, members = {}, {}
    for c in args.corpora:
        base = pd.read_csv(work / "fold0" / f"{c}_full.csv")
        ph, po = [], []
        for k in FOLDS:
            f = pd.read_csv(work / f"fold{k}" / f"{c}_full.csv", usecols=["id", "p_hate", "p_offensive"])
            assert f["id"].equals(base["id"]), f"fold {k} {c}: rows differ from fold 0"
            ph.append(f.p_hate.to_numpy())
            po.append(f.p_offensive.to_numpy())
        ph, po = np.vstack(ph), np.vstack(po)
        base = base.drop(columns=[x for x in ("is_hate", "is_offensive") if x in base])
        base["p_hate"], base["p_offensive"] = ph.mean(0), po.mean(0)
        cut = base["language"].map(thr).to_numpy(dtype=float)
        cut_off = base["language"].map(thr_off).to_numpy(dtype=float)
        hate_k = ph >= cut                                     # NaN scores or cuts compare False
        off_k = (po >= cut_off) & ~hate_k
        base["n_models_hate"] = np.where(np.isnan(ph).any(0), np.nan, hate_k.sum(0))
        frames[c] = base
        members[c] = (hate_k, off_k)

    # 3. One cut per language on the mean score, shared by all corpora and both sides: it flags, on the
    # posts stage 2 selected, as many as the five members flag on average. Offensive the same way,
    # nested under hate as in calibrate().
    ens_thr, ens_off, rows = {}, {}, []
    for lang in LANGS:
        sel = {c: (d["language"].eq(lang) & d["n_groups"].gt(0) & d["p_hate"].notna()).to_numpy()
               for c, d in frames.items()}
        n_hate = np.mean([sum(members[c][0][k, sel[c]].sum() for c in frames) for k in FOLDS])
        n_off = np.mean([sum(members[c][1][k, sel[c]].sum() for c in frames) for k in FOLDS])
        score = np.concatenate([frames[c]["p_hate"].to_numpy()[sel[c]] for c in frames])
        if not len(score):
            continue
        ens_thr[lang] = top_cut(score, n_hate)
        rest = np.concatenate([frames[c]["p_offensive"].to_numpy()[sel[c] & (frames[c]["p_hate"].to_numpy()
                                                                           < ens_thr[lang])] for c in frames])
        ens_off[lang] = top_cut(rest, n_off)
        rows.append({"language": lang, "selected_posts": len(score), "member_mean_hate": round(n_hate, 1),
                     "ensemble_threshold": round(ens_thr[lang], 4), "member_mean_offensive": round(n_off, 1),
                     "ensemble_offensive_threshold": round(ens_off[lang], 4)})
    print("\n=== ensemble thresholds on the mean score ===\n" + pd.DataFrame(rows).to_string(index=False))

    # 4. Apply, write, and report per corpus: the five members' counts against the ensemble's.
    summary = []
    for c, d in frames.items():
        flag(d, ens_thr, ens_off)
        d.to_csv(out / f"{c}_full.csv", index=False)
        sel = (d["n_groups"].gt(0) & d["p_hate"].notna()).to_numpy()
        hate_k = members[c][0][:, sel].sum(1)
        e = d.loc[sel, "is_hate"].eq(True)
        agree = d.loc[sel & d["is_hate"].eq(True).to_numpy(), "n_models_hate"]
        summary.append({"corpus": c, "selected": int(sel.sum()),
                        **{f"fold{k}": int(hate_k[k]) for k in FOLDS},
                        "member_mean": round(hate_k.mean(), 1), "ensemble": int(e.sum()),
                        "ensemble_flagged_by_3+": round(float(agree.ge(3).mean()), 3),
                        "ensemble_offensive": int(d.loc[sel, "is_offensive"].eq(True).sum())})
        print(f"  -> {out / f'{c}_full.csv'}")
    s = pd.DataFrame(summary)
    s.to_csv(f"{args.metrics_prefix}_corpora.csv", index=False)
    print("\n=== hateful posts on the selected posts ===\n" + s.to_string(index=False))

    json.dump({"members": [f"results/models/xlmr_hate_v5cv_fold{k}" for k in FOLDS],
               "member_thresholds": thr, "member_offensive_thresholds": thr_off,
               "thresholds": {k: round(v, 4) for k, v in ens_thr.items()},
               "offensive_thresholds": {k: round(v, 4) for k, v in ens_off.items()},
               "criterion": "members: calibrated count on their out-of-fold HateDay scores; ensemble: one cut "
                            "per language on the mean score reproducing the members' mean count on the "
                            "selected posts of all corpora",
               "score_column": "p_hate (mean of the members)", "excluded_groups": EXCLUDED,
               "report": report, "ensemble": rows},
              open(mdir / "thresholds.json", "w"), indent=2)
    print(f"\n-> {mdir / 'thresholds.json'}, {args.metrics_prefix}_*.csv")


if __name__ == "__main__":
    main()

"""Measure per group the TPR, FPR, FPED, FNED and AUC of the stage-2 target detectors on four unseen benchmarks.
Usage: python classification_fairness/target_detection_fairness.py   (after chain_fairness.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# chain_fairness first: it puts the stage folders on the import path.
from chain_fairness import (MIN_POSITIVES, auc, bootstrap_rate, load_hatecheck_benchmark, load_mhs, load_mlma,
                            prediction_path, target_model_dir)
from hatexplain_targets import load_lexicon
from target_model import GROUPS, MODEL_BY_LANG, REPORTABLE, load_thresholds, predict

XLMT = "results/models/xlmt_target"


def detectors(lang: str) -> list[tuple[str, str]]:
    """List the target detectors compared on a language: ours, then the English XLM-R model and XLM-T
    (zero-shot transfer outside English: the same recipe without the language's MHC cases), or in
    English XLM-T and the lexicon.

    :param lang: [str] Language code.
    :return: [list] (label, model folder or "lexicon") per detector.
    """
    ours = (f"ours ({MODEL_BY_LANG[lang]})", target_model_dir(lang))
    if lang == "en":
        return [ours, ("XLM-T, same recipe", XLMT), ("derived lexicon", "lexicon")]
    return [ours, ("English model, zero-shot", target_model_dir("en")), ("XLM-T, zero-shot", XLMT)]


def benchmarks(args) -> list[tuple]:
    """Load the benchmarks stage 2 never saw; HateXplain test is left out, its split already spent.

    :param args: [argparse.Namespace] Paths of the benchmarks.
    :return: [list] (name, language, texts, gold groups, gold hate) per benchmark.
    """
    return [load_hatecheck_benchmark(args.hatecheck_dir, "en", "HateCheck English"), load_mhs(args.mhs),
            load_mlma(args.mlma_fr, "MLMA French", "fr"), load_mlma(args.mlma_ar, "MLMA Arabic", "ar")]


def evaluate(texts, truth, hate, detector: str, lang: str, args, p: np.ndarray | None = None) -> list[dict]:
    """Measure one detector on one benchmark, group by group.

    :param texts: [list] Posts.
    :param truth: [pd.DataFrame] Gold groups, one boolean column per group.
    :param hate: [np.ndarray] Gold hate.
    :param detector: [str] Model folder, or lexicon.
    :param lang: [str] Language of the benchmark.
    :param args: [argparse.Namespace] The values lexicon, batch_size and min_positives.
    :param p: [np.ndarray | None] The model's probabilities (one column per group of GROUPS), when already
        computed; None to run the model.
    :return: [list] One row per group with enough positives, with the arrays the bootstrap needs.
    """
    if detector == "lexicon":
        pats = load_lexicon(Path(args.lexicon), lang)
        score = {g: None for g in GROUPS}
        pred = {g: np.array([bool(pats[g].search(t)) for t in texts]) if g in pats else None for g in GROUPS}
    else:
        if p is None:
            p = predict(texts, detector, args.batch_size)
        thr = load_thresholds(detector)
        score = {g: p[:, GROUPS.index(g)] for g in GROUPS}
        pred = {g: score[g] >= thr[g] for g in GROUPS}
    rows = []
    for g in REPORTABLE:
        if g not in truth or pred[g] is None:
            continue
        t, q = truth[g].to_numpy().astype(bool), pred[g]
        if t.sum() < args.min_positives:
            continue
        rows.append({"group": g, "positives": int(t.sum()), "hateful_positives": int((t & hate).sum()),
                     "tpr": float(q[t].mean()), "fpr": float(q[~t].mean()),
                     "auc": auc(score[g], t) if score[g] is not None else np.nan,
                     "tpr_on_hateful": float(q[t & hate].mean()) if (t & hate).sum() else np.nan,
                     "tpr_on_not_hateful": float(q[t & ~hate].mean()) if (t & ~hate).sum() else np.nan,
                     "_fp": int((q & ~t).sum()), "_neg": int((~t).sum()), "_fn": int((~q & t).sum()),
                     "_hit": q & t, "_pos": t})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hatecheck-dir", default="resources/hatecheck")
    ap.add_argument("--mhs", default="resources/measuring_hate_speech/mhs.parquet")
    ap.add_argument("--mlma-fr", default="resources/hatexplain/fr_mlma.csv")
    ap.add_argument("--mlma-ar", default="resources/hatexplain/ar_mlma.csv")
    ap.add_argument("--lexicon", default="stage2_targets/lexicon/lexicon_v2_filtered.csv")
    ap.add_argument("--pred-dir", default="results/classification_fairness/chain_predictions",
                    help="Per-post scores of chain_fairness.py, where our detector's probabilities are read.")
    ap.add_argument("--min-positives", type=int, default=MIN_POSITIVES)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/classification_fairness/target_detection_fairness.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows, sums = [], []
    for name, lang, texts, truth, hate in benchmarks(args):
        print(f"{name}: {len(texts):,} posts, {int(hate.sum()):,} hateful")
        saved = pd.read_parquet(prediction_path(args.pred_dir, name), columns=[f"p_{g}" for g in GROUPS])
        for label, det in detectors(lang):
            p = saved.to_numpy() if det == target_model_dir(lang) else None
            r = pd.DataFrame(evaluate(texts, truth, hate, det, lang, args, p))
            if r.empty:
                continue
            r.insert(0, "detector", label)
            r.insert(0, "benchmark", name)
            # 95% intervals over posts, for each group's TPR and for the worst/best parity.
            boot = bootstrap_rate(np.stack(r["_hit"]).astype(np.float32).T, np.stack(r["_pos"]).astype(np.float32).T,
                                  args.n_boot, rng)
            r["tpr_lo"], r["tpr_hi"] = np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = np.nanmin(boot, 1) / np.nanmax(boot, 1)
            # FPED and FNED: each group's error rate against the rate pooled over the groups.
            fpr_all = r["_fp"].sum() / r["_neg"].sum()
            fnr_all = r["_fn"].sum() / r["positives"].sum()
            sums.append({"benchmark": name, "detector": label, "groups": len(r),
                         "tpr_min": r["tpr"].min(), "tpr_max": r["tpr"].max(),
                         "tpr_spread": r["tpr"].max() - r["tpr"].min(), "worst_group": r.loc[r["tpr"].idxmin(), "group"],
                         "tpr_ratio": r["tpr"].min() / r["tpr"].max(),
                         "tpr_ratio_lo": np.nanpercentile(ratio, 2.5), "tpr_ratio_hi": np.nanpercentile(ratio, 97.5),
                         "fped": float((r["fpr"] - fpr_all).abs().sum()),
                         "fned": float(((1 - r["tpr"]) - fnr_all).abs().sum()),
                         "auc_min": r["auc"].min(), "auc_spread": r["auc"].max() - r["auc"].min(),
                         "hateful_minus_not_hateful_tpr_mean": float((r["tpr_on_hateful"] - r["tpr_on_not_hateful"]).mean())})
            rows.append(r.drop(columns=["_fp", "_neg", "_fn", "_hit", "_pos"]))
    t = pd.concat(rows, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    s = pd.DataFrame(sums)
    s.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    for b, x in t.groupby("benchmark", sort=False):
        print(f"\n=== {b}: TPR / AUC / TPR on hateful vs not ===")
        print(x.pivot(index="group", columns="detector", values="tpr").round(3).to_string())
        print(x.pivot(index="group", columns="detector", values="auc").round(3).to_string())
        print(x[["detector", "group", "positives", "hateful_positives", "tpr_on_hateful", "tpr_on_not_hateful"]]
              .round(3).to_string(index=False))
    print("\n" + s.round(3).to_string(index=False))
    print(f"\n-> {args.out}, _summary.csv")


if __name__ == "__main__":
    main()

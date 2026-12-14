"""Score the target models on MLMA's target-group task as its authors do, and against their retrained baseline.
Usage: python stage2_targets/benchmarks/compare_with_mlma.py   (results/stage2_targets/benchmarks/vs_mlma*.csv)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score as sk_f1
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from target_model import GROUPS, MODEL_BY_LANG, f1, load_thresholds, predict  # noqa: E402

# MLMA_MAP of target_model.py with `refugees` and `immigrants` as one class, which the taxonomy does not separate.
TO_OURS = {"african_descent": "black people", "immigrants|refugees": "immigrants",
           "muslims": "Muslims", "jews": "jews", "women": "women", "gay": "gay people",
           "special_needs": "disabled people"}
OURS_TO_THEIRS = {v: k for k, v in TO_OURS.items()}
MERGE = {"refugees": "immigrants|refugees", "immigrants": "immigrants|refugees"}
MODELS = {lang: f"results/models/{MODEL_BY_LANG[lang]}" for lang in ("en", "fr", "ar")}
PUBLISHED_LR = {"en": 0.18, "fr": 0.33, "ar": 0.40}  # published macro F1 of the baseline, target group


def operating_point(probs: np.ndarray, model_dir: str) -> np.ndarray:
    """Answer one MLMA class per row as the pipeline runs: the top group among those above their thresholds.

    :param probs: [np.ndarray] Probability of each group, one row per post.
    :param model_dir: [str] Folder of the model, for its thresholds.
    :return: [np.ndarray] MLMA class, or <none> when no group passes, one per row.
    """
    thr = load_thresholds(model_dir)
    passing = np.where(probs >= np.array([thr[g] for g in GROUPS]), probs, -1.0)
    choice = pd.Series(np.array(GROUPS)[passing.argmax(axis=1)]).map(OURS_TO_THEIRS).fillna("<none>")
    return np.where(passing.max(axis=1) >= 0, choice, "<none>")


def clean_text(text: str) -> str:
    """Clean a text as the code of MLMA does: fold accents, lowercase, punctuation to spaces, drop English stop words.

    :param text: [str] Text.
    :return: [str] Cleaned text.
    """
    for pat, rep in (("[éêėè]", "e"), ("[âà]", "a"), ("ô", "o"), ("œ", "oe"), ("[ûù]", "e"),
                     ("[îï]", "e"), ("’", "'"), ("—", "_")):
        text = re.sub(pat, rep, text)
    text = re.sub(r"[/(){}\[\]\|,;]", " ", text.replace("\\", "").lower())
    return " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS)


def lr_out_of_fold(texts: pd.Series, labels: pd.Series, seed: int) -> tuple[np.ndarray, list[float]]:
    """Predict each tweet with a baseline trained on the other folds, on the labels of MLMA.

    :param texts: [pd.Series] Tweets.
    :param labels: [pd.Series] MLMA target classes.
    :param seed: [int] Seed of the folds.
    :return: [tuple] Out-of-fold predictions, and the macro F1 of each fold.
    """
    pred = np.empty(len(texts), dtype=object)
    fold_f1 = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    x = texts.map(clean_text).to_numpy()
    y = labels.to_numpy()
    for tr, te in skf.split(x, y):
        # liblinear one-vs-rest, the default solver of the original baseline.
        model = Pipeline([("vect", CountVectorizer()), ("tfidf", TfidfTransformer()),
                          ("clf", LogisticRegression(C=1e5, solver="liblinear",
                                                     random_state=seed))])
        model.fit(x[tr], y[tr])
        pred[te] = model.predict(x[te])
        fold_f1.append(sk_f1(y[te], pred[te], average="macro"))
    return pred, fold_f1


def macro(gold: np.ndarray, pred: np.ndarray, classes: list[str]) -> float:
    """Compute the macro F1 over a set of classes.

    :param gold: [np.ndarray] True classes.
    :param pred: [np.ndarray] Predicted classes.
    :param classes: [list] Classes to average over.
    :return: [float] Macro F1.
    """
    return float(np.mean([f1(gold == c, pred == c) for c in classes]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlma", default="resources/hatexplain/{lang}_mlma.csv")
    ap.add_argument("--seed", type=int, default=42, help="Seed of the baseline's folds and of the bootstrap.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", default="results/stage2_targets/benchmarks")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows, per_class, lr_summary, lr_per_class = [], [], [], []
    for lang, model_dir in MODELS.items():
        d = pd.read_csv(args.mlma.format(lang=lang))
        gold = d["group"].astype(str).replace(MERGE)
        probs = predict(d["tweet"].astype(str).tolist(), model_dir, args.batch_size)
        # Single-label task: the forced choice takes the top group, as their protocol; at the operating point a post
        # under every threshold selects nothing.
        top = probs.argmax(axis=1)
        forced = pd.Series(np.array(GROUPS)[top]).map(OURS_TO_THEIRS).fillna("<none>").to_numpy()
        operating = operating_point(probs, model_dir)

        classes = sorted(gold.unique())
        covered = [c for c in classes if c in TO_OURS]
        for mode, pred in (("forced choice (their protocol)", forced),
                           ("our operating point, may select nothing", operating)):
            f1s = {c: f1((gold == c).to_numpy(), pred == c) for c in classes}
            per_class += [{"language": lang, "mode": mode, "mlma_class": c, "n": int((gold == c).sum()),
                           "we_can_predict_it": c in TO_OURS, "f1": f1s[c]} for c in classes]
            rows.append({"language": lang, "mode": mode,
                         "scoring": "macro F1 over ALL their classes", "classes": len(classes),
                         "rows": len(d), "macro_f1": float(pd.Series(list(f1s.values())).mean())})
            rows.append({"language": lang, "mode": mode,
                         "scoring": "macro F1 over the classes we cover", "classes": len(covered),
                         "rows": int(gold.isin(covered).sum()),
                         "macro_f1": float(pd.Series([f1s[c] for c in covered]).mean())})
        print(f"{lang}: {len(d):,} rows, {len(classes)} classes, {len(covered)} of them ours")

        # Their baseline, trained on the original labels (refugees and immigrants apart) and scored merged, against
        # the target model at its operating point.
        gold, covered = gold.to_numpy(), sorted(covered)
        lr_raw, fold_f1 = lr_out_of_fold(d["tweet"].astype(str), d["group"].astype(str), args.seed)
        lr = pd.Series(lr_raw).replace(MERGE).to_numpy()
        for c in covered:
            lr_per_class.append({"language": lang, "mlma_class": c, "n": int((gold == c).sum()),
                                 "f1_ours": f1(gold == c, operating == c), "f1_lr": f1(gold == c, lr == c)})
        diffs = []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(d), len(d))
            diffs.append(macro(gold[i], operating[i], covered) - macro(gold[i], lr[i], covered))
        lr_summary.append({
            "language": lang, "rows": len(d), "classes_ours": len(covered),
            "lr_all_classes_their_scoring_mean_of_folds": float(np.mean(fold_f1)),
            "lr_all_classes_published": PUBLISHED_LR[lang],
            "macro_ours_our_classes": macro(gold, operating, covered),
            "macro_lr_our_classes": macro(gold, lr, covered),
            "diff_ci_low": float(np.percentile(diffs, 2.5)),
            "diff_ci_high": float(np.percentile(diffs, 97.5))})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "vs_mlma.csv", index=False)
    pd.DataFrame(per_class).to_csv(out / "vs_mlma_per_class.csv", index=False)
    pd.DataFrame(lr_summary).to_csv(out / "vs_mlma_lr.csv", index=False)
    pd.DataFrame(lr_per_class).to_csv(out / "vs_mlma_lr_per_class.csv", index=False)
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    print("\n" + pd.DataFrame(lr_summary).round(3).T.to_string())
    print(f"\n-> {out}/vs_mlma*.csv")


if __name__ == "__main__":
    main()

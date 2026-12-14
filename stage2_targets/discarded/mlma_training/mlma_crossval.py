"""Prepare the MLMA folds of the target model, evaluate its out-of-fold scores or write its thresholds (fr, ar).
Usage: python stage2_targets/discarded/mlma_training/mlma_crossval.py prepare | evaluate | thresholds
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from target_model import GROUPS, MLMA_MAP, MODEL_BY_LANG, predict  # noqa: E402

LANGS = {"fr": "french", "ar": "arabic"}
CURRENT = {lang: f"results/models/{MODEL_BY_LANG[lang]}" for lang in LANGS}
MIN_POSITIVES = 10          # under ten positives an F1 or an AUC is noise, not a measure
# Excluded from every reported rate, so tuning them would only change which posts reach stage 3.
UNTUNED = ("disabled people", "indigenous people")


def load_mlma(lang: str) -> pd.DataFrame:
    """Read MLMA with one 0/1 column per group; rows of a group outside MLMA_MAP are negatives for every group.

    :param lang: [str] fr or ar.
    :return: [pd.DataFrame] One row per tweet, with row_id, text, mapped group and the group columns.
    """
    d = pd.read_csv(f"resources/hatexplain/{lang}_mlma.csv")
    d["mapped"] = d["group"].astype(str).str.strip().str.lower().map(MLMA_MAP)
    d = d.reset_index(drop=True)
    d["row_id"] = np.arange(len(d))
    d["text"] = d["tweet"].astype(str)
    for g in GROUPS:
        d[g] = (d["mapped"] == g).astype(int)
    return d


def stratified_folds(labels: pd.Series, k: int, seed: int) -> np.ndarray:
    """Assign each row to a fold, spreading each class (including none) evenly over the folds.

    :param labels: [pd.Series] Group of each row, NaN when outside the taxonomy.
    :param k: [int] Number of folds.
    :param seed: [int] Seed of the permutation.
    :return: [np.ndarray] Fold index of each row.
    """
    rng = np.random.default_rng(seed)
    fold = np.empty(len(labels), dtype=int)
    for _, idx in labels.fillna("none").groupby(labels.fillna("none")).groups.items():
        idx = rng.permutation(np.asarray(idx))
        fold[idx] = np.arange(len(idx)) % k
    return fold


def prepare(args) -> None:
    """Write the folds and the train and test file of each fold, per language.

    :param args: [argparse.Namespace] Command-line arguments (k, seed, work_dir).
    """
    for lang in LANGS:
        d = load_mlma(lang)
        d["fold"] = stratified_folds(d["mapped"], args.k, args.seed)
        work = Path(args.work_dir) / lang
        work.mkdir(parents=True, exist_ok=True)
        d[["row_id", "fold", "group", "mapped"]].to_csv(work / "folds.csv", index=False)
        for f in range(args.k):
            d[d["fold"] != f][["row_id", "text"] + GROUPS].to_csv(work / f"fold{f}_train.csv", index=False)
            d[d["fold"] == f][["row_id", "text"]].to_csv(work / f"fold{f}_test.csv", index=False)
        print(f"{lang}: {len(d)} rows, {int(d['mapped'].notna().sum())} in the taxonomy; positives "
              + ", ".join(f"{g} {int(d[g].sum())}" for g in GROUPS if d[g].sum()) + f" -> {work}")


def f1_at(y: np.ndarray, s: np.ndarray, t: float) -> float:
    """Compute the F1 of scores cut at a threshold.

    :param y: [np.ndarray] Boolean truth.
    :param s: [np.ndarray] Scores.
    :param t: [float] Threshold.
    :return: [float] F1.
    """
    p = s >= t
    tp = int((p & y).sum())
    return 2 * tp / max(int(p.sum()) + int(y.sum()), 1)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Compute the ROC AUC from ranks.

    :param y: [np.ndarray] Boolean truth.
    :param s: [np.ndarray] Scores.
    :return: [float] AUC.
    """
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Choose the threshold that maximises F1 on a 0.05 grid (SCut).

    :param y: [np.ndarray] Boolean truth.
    :param s: [np.ndarray] Scores.
    :return: [float] Best threshold, 0.50 when no threshold finds a positive.
    """
    grid = np.arange(0.05, 0.96, 0.05)
    f = [f1_at(y, s, t) for t in grid]
    return float(grid[int(np.argmax(f))]) if max(f) > 0 else 0.5


def evaluate(args) -> None:
    """Compare the out-of-fold scores with the current model on the same rows, per language and group.

    :param args: [argparse.Namespace] Command-line arguments (k, work_dir, suffix, batch_size, out).
    """
    rows = []
    for lang in LANGS:
        work = Path(args.work_dir) / lang
        d = load_mlma(lang).merge(pd.read_csv(work / "folds.csv")[["row_id", "fold"]], on="row_id")
        scored = [work / f"fold{f}_scores{args.suffix}.csv" for f in range(args.k)
                  if (work / f"fold{f}_scores{args.suffix}.csv").exists()]
        if not scored:
            print(f"\n== {lang}: no fold scored yet, skipped")
            continue
        oof = pd.concat([pd.read_csv(p) for p in scored])
        done = sorted(d.loc[d["row_id"].isin(oof["row_id"]), "fold"].unique())
        d = d[d["fold"].isin(done)].merge(oof, on="row_id")
        cur = predict(d["text"].tolist(), CURRENT[lang], args.batch_size)
        models = {"current (no MLMA)": cur, "with MLMA folds": d[[f"p_{g}" for g in GROUPS]].to_numpy()}
        print(f"\n== {lang}: folds scored {done}, {len(d)} rows")
        for g in GROUPS:
            y = d[g].to_numpy().astype(bool)
            if y.sum() < MIN_POSITIVES:
                continue
            j = GROUPS.index(g)
            for name, s in models.items():
                # Thresholds for a fold come from the OTHER folds only, so no row tunes its own.
                tuned = np.zeros(len(d), dtype=bool)
                for f in done:
                    m = (d["fold"] == f).to_numpy()
                    t = best_threshold(y[~m], s[~m, j]) if len(done) > 1 else 0.5
                    tuned[m] = s[m, j] >= t
                tp = int((tuned & y).sum())
                # MLMA has one label per row, so recall on its positives is the only unbiased measure.
                rows.append({"language": lang, "group": g, "model": name, "positives": int(y.sum()),
                             "recall_at_050": float((s[y, j] >= 0.5).mean()),
                             "auc": auc(y, s[:, j]), "f1_at_050": f1_at(y, s[:, j], 0.5),
                             "f1_tuned_other_folds": 2 * tp / max(int(tuned.sum()) + int(y.sum()), 1)})
    t = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    m = t.groupby(["language", "model"])[["recall_at_050", "auc", "f1_at_050", "f1_tuned_other_folds"]].mean()
    print("\nmean over groups with at least ten positives\n" + m.round(3).to_string() + f"\n-> {out}")


def write_thresholds(args) -> None:
    """Write the thresholds of the final model, tuned on all out-of-fold scores.

    Only groups with MIN_POSITIVES positives and not in UNTUNED are tuned, the others get 0.50; the thresholds
    the training script tuned on its validation split are kept as thresholds_tuned_on_val.json.

    :param args: [argparse.Namespace] Command-line arguments (k, work_dir).
    """
    import json
    for lang in LANGS:
        work = Path(args.work_dir) / lang
        d = load_mlma(lang).merge(pd.concat([pd.read_csv(work / f"fold{f}_scores.csv") for f in range(args.k)]),
                                  on="row_id")
        thr = {}
        for g in GROUPS:
            y = d[g].to_numpy().astype(bool)
            tuned = y.sum() >= MIN_POSITIVES and g not in UNTUNED
            thr[g] = best_threshold(y, d[f"p_{g}"].to_numpy()) if tuned else 0.5
        model_dir = Path(f"{CURRENT[lang]}_mlma")
        own = model_dir / "thresholds.json"
        if own.exists() and not (model_dir / "thresholds_tuned_on_val.json").exists():
            own.rename(model_dir / "thresholds_tuned_on_val.json")
        json.dump(thr, open(own, "w"), indent=2)
        print(f"{lang}: " + ", ".join(f"{g} {t:.2f}" for g, t in thr.items()) + f" -> {own}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "evaluate", "thresholds"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work-dir", default="results/stage2_targets/discarded/mlma_crossval")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/stage2_targets/discarded/mlma_crossval.csv")
    ap.add_argument("--suffix", default="", help="Score files of a variant, e.g. _posonly.")
    args = ap.parse_args()
    {"prepare": prepare, "evaluate": evaluate, "thresholds": write_thresholds}[args.step](args)


if __name__ == "__main__":
    main()

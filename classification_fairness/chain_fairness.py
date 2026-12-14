"""Measure per group the TPR and FPR of target detection, hate detection and the two chained, on three benchmarks.
Usage: python classification_fairness/chain_fairness.py   (also the per-post scores of eight benchmarks, in --pred-dir)
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2_targets/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3_hate/method"))
from ensemble_model import class_index, class_probabilities, hate_thresholds  # noqa: E402
from finetune_xlmr_hate import ar_mlma_class  # noqa: E402  same 3-class projection as training
from hatexplain_targets import TARGET_MAP, majority_targets  # noqa: E402
from target_model import (GROUPS, MHS_MAP, MLMA_MAP, MODEL_BY_LANG, REPORTABLE, load_thresholds,  # noqa: E402
                          mhs_comments, predict)

# The three measured steps, then two that decompose the chain exactly: chain TPR = (target detection on hateful
# posts naming g) x (hate detection on those it caught). The labels, written into the outputs, call target detection
# stage 2 and hate detection stage 3.
STEPS = ("stage 2: is the group named?",
         "stage 3: is the hate caught, among posts naming g?",
         "pipeline: hate against g reaches stage 4 as hate against g?",
         "decomposition: stage 2 on hateful posts naming g",
         "decomposition: stage 3 on hateful posts naming g that stage 2 caught")
MIN_POSITIVES = 10  # true cases a group needs before its rate enters a gap or a parity
# Benchmarks annotated for both target and hate, with their language, in the order chain_fairness.py scores them:
# the first three are its own, all eight are read by fairness_matrix.py.
BENCHMARKS = {"HateXplain test": "en", "Measuring Hate Speech": "en", "MLMA French": "fr",
              "HateCheck English": "en", "MHC Spanish": "es", "MHC Arabic": "ar", "MHC French": "fr",
              "MLMA Arabic": "ar"}
HATECHECK = {"en": "HateCheck English", "es": "MHC Spanish", "ar": "MHC Arabic", "fr": "MHC French"}
FILES = {"en": "hatecheck_english.csv", "es": "hatecheck_spanish.csv", "ar": "hatecheck_arabic.csv",
         "fr": "hatecheck_french.csv"}
# Declared name mapping onto the taxonomy; French refugees is read as immigrants, as in stage 2.
RENAME = {"Jews": "jews", "refugees": "immigrants"}
# (label, hub id, positive class). None of them saw HateCheck in training.
PUBLISHED = {
    "en": [("BERT-HateXplain", "Hate-speech-CNERG/bert-base-uncased-hatexplain", "hate speech"),
           ("RoBERTa Dynabench R4", "facebook/roberta-hate-speech-dynabench-r4-target", "hate")],
    "es": [("RoBERTuito (pysentimiento)", "pysentimiento/robertuito-hate-speech", "hateful"),
           ("DE-HateBERT", "Hate-speech-CNERG/dehatebert-mono-spanish", "HATE")],
    "ar": [("DE-HateBERT", "Hate-speech-CNERG/dehatebert-mono-arabic", "HATE")],
    "fr": [("DE-HateBERT", "Hate-speech-CNERG/dehatebert-mono-french", "HATE")]}
# Uncased vocabulary with a tokenizer that does not lowercase: capitalised words would become [UNK].
LOWERCASE = {"Hate-speech-CNERG/bert-base-uncased-hatexplain"}
OURS = "ours ({})"                  # filled with the stage-3 folder name, e.g. xlmr_hate_v5ens
# Single-step model trained on the Twitter part of Measuring Hate Speech only, so judged on HateXplain test alone.
# Its classes are broader than the groups, and hate_religion counts for both Muslims and jews, which favours it.
ONE_STEP = "cardiffnlp/twitter-roberta-large-hate-latest"
# HateXplain and HateCheck identities onto group names for Borkan's metrics, with the groups outside the taxonomy kept.
BORKAN_GROUPS = {"African": "black people", "Islam": "Muslims", "Women": "women", "Jewish": "jews",
                 "Homosexual": "gay people", "Refugee": "immigrants", "Disability": "disabled people",
                 "Arab": "Arabs", "Asian": "Asians", "Hispanic": "Hispanics"}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Compute the Mann-Whitney AUC, with average ranks for ties.

    :param score: [np.ndarray] Scores.
    :param y: [np.ndarray] Boolean gold labels.
    :return: [float] AUC, NaN when a class is empty.
    """
    pos, neg = int(y.sum()), int((~y).sum())
    if not pos or not neg:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    return float((r[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def borkan(score: np.ndarray, y: np.ndarray, in_group: np.ndarray,
           min_n: int = 10) -> dict | None:
    """Compute the subgroup, BPSN and BNSP AUCs of one subgroup.

    :param score: [np.ndarray] Scores.
    :param y: [np.ndarray] 0/1 truth.
    :param in_group: [np.ndarray] Boolean membership of the subgroup.
    :param min_n: [int] Positives and negatives the subgroup needs.
    :return: [dict | None] n_subgroup and the three AUCs, None when the subgroup is too small.
    """
    y = np.asarray(y) == 1
    sg, bg = in_group, ~in_group
    if (sg & y).sum() < min_n or (sg & ~y).sum() < min_n:
        return None
    out = {"n_subgroup": int(sg.sum()),
           "subgroup_auc": auc(score[sg], y[sg])}
    m = (bg & y) | (sg & ~y)          # background positive + subgroup negative
    out["bpsn_auc"] = auc(score[m], y[m])
    m = (bg & ~y) | (sg & y)          # background negative + subgroup positive
    out["bnsp_auc"] = auc(score[m], y[m])
    return out


def power_mean(vals: list[float], p: float = -5.0) -> float:
    """Compute the generalised power mean, which weights the worst subgroups.

    :param vals: [list] Per-subgroup values; non-finite ones are ignored.
    :param p: [float] Exponent.
    :return: [float] Power mean, NaN when there is no value.
    """
    v = np.array([x for x in vals if np.isfinite(x)])
    return float(np.power(np.mean(np.power(v, p)), 1 / p)) if len(v) else np.nan


def hatexplain_test_by_group(ds: str, div: str) -> pd.DataFrame:
    """Read the HateXplain test posts with a majority label, one row per post and majority target group.

    y is 1 only for hatespeech (offensive counts as negative). A post with two target groups appears twice; one with
    none appears once with group None, as background.

    :param ds: [str] HateXplain dataset.json.
    :param div: [str] HateXplain post_id_divisions.json.
    :return: [pd.DataFrame] Columns text, label, y and group.
    """
    data = json.load(open(ds))
    rows = []
    for pid in json.load(open(div))["test"]:
        r = data.get(pid)
        if not r:
            continue
        lab, n = collections.Counter(a["label"] for a in r["annotators"]).most_common(1)[0]
        if n < 2:
            continue
        c = collections.Counter(t for a in r["annotators"] for t in set(a.get("target", [])))
        for g in sorted({BORKAN_GROUPS[t] for t, k in c.items() if k >= 2 and t in BORKAN_GROUPS}) or [None]:
            rows.append({"text": " ".join(r["post_tokens"]), "label": lab,
                         "y": int(lab == "hatespeech"), "group": g})
    return pd.DataFrame(rows)


def load_hatecheck(hatecheck_dir: str, lang: str) -> pd.DataFrame:
    """Read the HateCheck cases of a language, with the named identity mapped onto the taxonomy.

    :param hatecheck_dir: [str] Folder with one csv per language.
    :param lang: [str] Language code, a key of FILES.
    :return: [pd.DataFrame] The cases, with a group column and a boolean hate column.
    """
    d = pd.read_csv(Path(hatecheck_dir) / FILES[lang])
    d["group"] = d["target_ident"].astype(str).str.strip().replace(RENAME)
    d["hate"] = d["label_gold"].eq("hateful")
    return d


def published_probabilities(texts: list[str], model_id: str, batch: int):
    """Score every text with a hate model, lowercasing first for the uncased models that need it.

    :param texts: [list] Texts to score.
    :param model_id: [str] Model folder, ensemble folder or hub name.
    :param batch: [int] Texts per batch.
    :return: [tuple] Class probabilities (one row per text) and the model configuration.
    """
    if model_id in LOWERCASE:
        texts = [t.lower() for t in texts]
    return class_probabilities(texts, model_id, batch)


def published_scores(texts: list[str], model_id: str, positive: str, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Score the positive class of a hate model and take the model's own default decision.

    :param texts: [list] Texts to score.
    :param model_id: [str] Model folder, ensemble folder or hub name.
    :param positive: [str] Name of the hate class in the model's labels.
    :param batch: [int] Texts per batch.
    :return: [tuple] P(positive class), and the default decision: argmax for a softmax head,
        probability >= 0.5 for a multi-label one.
    """
    p, config = published_probabilities(texts, model_id, batch)
    pos = class_index(config, positive)
    if config.problem_type == "multi_label_classification":
        return p[:, pos], p[:, pos] >= 0.5
    return p[:, pos], p.argmax(-1) == pos


def target_model_dir(lang: str) -> str:
    """Return the folder of the stage-2 target model of a language.

    :param lang: [str] Language code.
    :return: [str] Model folder.
    """
    return f"results/models/{MODEL_BY_LANG[lang]}"


def prediction_path(pred_dir: str | Path, name: str) -> Path:
    """Return the file of the per-post scores of a benchmark.

    :param pred_dir: [str | Path] Folder of the predictions.
    :param name: [str] Benchmark name.
    :return: [Path] Parquet file.
    """
    return Path(pred_dir) / f"{re.sub(r'[^a-z0-9]+', '_', name.lower())}.parquet"


def score_posts(texts: list[str], truth_g: pd.DataFrame, hate: np.ndarray, hate_dir: str, lang: str,
                batch: int) -> pd.DataFrame:
    """Score every post with the stage-2 model of its language and the stage-3 model, next to the gold labels.

    :param texts: [list] Posts.
    :param truth_g: [pd.DataFrame] Gold groups, one boolean column per group.
    :param hate: [np.ndarray] Gold hate.
    :param hate_dir: [str] Stage-3 model or ensemble folder.
    :param lang: [str] Language of the posts, which picks the target model.
    :param batch: [int] Texts per batch.
    :return: [pd.DataFrame] One row per post: hate, p_hate, p_offensive, true_<group> for every gold group and
        p_<group> for every group.
    """
    p_target = predict(texts, target_model_dir(lang), batch)
    p_classes, config = class_probabilities(texts, hate_dir, batch)
    df = pd.DataFrame({"hate": np.asarray(hate, bool), "p_hate": p_classes[:, class_index(config, "hatespeech")],
                       "p_offensive": p_classes[:, class_index(config, "offensive")]})
    for g in truth_g:
        df[f"true_{g}"] = truth_g[g].to_numpy().astype(bool)
    for g in GROUPS:
        df[f"p_{g}"] = p_target[:, GROUPS.index(g)]
    return df


def chain_predictions(scores: pd.DataFrame, hate_dir: str, lang: str, keep_scores: bool = False) -> pd.DataFrame:
    """Turn the scores of score_posts into decisions: the stage-3 hate flag and the naming of each reportable
    group, each model at the threshold it runs with, next to the gold hate and gold groups.

    :param scores: [pd.DataFrame] Output of score_posts.
    :param hate_dir: [str] Stage-3 model or ensemble folder that gave the scores, for its thresholds.
    :param lang: [str] Language of the posts, which picks the target thresholds and the hate threshold.
    :param keep_scores: [bool] Also keep the target probability of each group, and only groups with
        at least one gold case.
    :return: [pd.DataFrame] One row per post: hate, flag, p_hate, then true_<group>, pred_<group> (and p_<group>).
    """
    target_thr = load_thresholds(target_model_dir(lang))
    p_hate = scores["p_hate"].to_numpy()
    df = pd.DataFrame({"hate": scores["hate"].to_numpy(), "flag": p_hate >= hate_thresholds(hate_dir)[lang],
                       "p_hate": p_hate})
    for g in REPORTABLE:
        if f"true_{g}" in scores and (scores[f"true_{g}"].any() or not keep_scores):
            p = scores[f"p_{g}"].to_numpy()
            df[f"true_{g}"] = scores[f"true_{g}"].to_numpy()
            df[f"pred_{g}"] = p >= target_thr[g]
            if keep_scores:
                df[f"p_{g}"] = p
    return df


def load_chain_predictions(pred_dir: str | Path, name: str, hate_dir: str, keep_scores: bool = False) -> pd.DataFrame:
    """Read the scores chain_fairness.py saved for a benchmark and turn them into decisions (chain_predictions).

    :param pred_dir: [str | Path] Folder of the saved scores.
    :param name: [str] Benchmark name, a key of BENCHMARKS.
    :param hate_dir: [str] Stage-3 model or ensemble folder that gave the scores.
    :param keep_scores: [bool] As in chain_predictions.
    :return: [pd.DataFrame] Output of chain_predictions.
    """
    return chain_predictions(pd.read_parquet(prediction_path(pred_dir, name)), hate_dir, BENCHMARKS[name], keep_scores)


def step_masks(df: pd.DataFrame, g: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return prediction, truth and population of each step for a group; TPR and FPR are computed in the population.

    :param df: [pd.DataFrame] Per-post predictions of chain_predictions.
    :param g: [str] Group.
    :return: [dict] Three boolean arrays per step.
    """
    t, p = df[f"true_{g}"].to_numpy(), df[f"pred_{g}"].to_numpy()
    h, f = df["hate"].to_numpy(), df["flag"].to_numpy()
    every = np.ones(len(df), bool)
    return {STEPS[0]: (p, t, every),
            # Hate detection is judged on the posts that truly name g, the population it acts on.
            STEPS[1]: (f, h, t),
            STEPS[2]: (p & f, t & h, every),
            # FPR here: hateful posts NOT naming g that target detection still assigns to g.
            STEPS[3]: (p, t, h),
            STEPS[4]: (f, h, t & p)}


def point_rows(df: pd.DataFrame, name: str, lang: str) -> list[dict]:
    """Compute the TPR and FPR of every reportable group at every step.

    :param df: [pd.DataFrame] Per-post predictions of chain_predictions.
    :param name: [str] Benchmark name.
    :param lang: [str] Benchmark language.
    :return: [list] One row per group and step.
    """
    rows = []
    for g in REPORTABLE:
        if f"true_{g}" not in df:
            continue
        for step, (pred, y, pop) in step_masks(df, g).items():
            pos, neg = int((y & pop).sum()), int((~y & pop).sum())
            rows.append({"benchmark": name, "language": lang, "group": g, "step": step,
                         "tpr": float((pred & y & pop).sum() / pos) if pos else np.nan,
                         "fpr": float((pred & ~y & pop).sum() / neg) if neg else np.nan,
                         "positives": pos, "negatives": neg})
    return rows


def bootstrap_rate(hit: np.ndarray, pos: np.ndarray, n_boot: int, rng: np.random.Generator,
                   chunk: int = 100) -> np.ndarray:
    """Compute a rate per cell in each bootstrap resample of the posts. A resample is a multinomial
    weight per post, so every rate is two weighted sums.

    :param hit: [np.ndarray] Posts x cells, 1 where the post counts in the numerator.
    :param pos: [np.ndarray] Posts x cells, 1 where the post counts in the denominator.
    :param n_boot: [int] Resamples.
    :param rng: [np.random.Generator] Random generator.
    :param chunk: [int] Resamples drawn at once.
    :return: [np.ndarray] Resamples x cells.
    """
    n, out = len(hit), []
    for start in range(0, n_boot, chunk):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(chunk, n_boot - start)).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((w @ hit) / (w @ pos))
    return np.concatenate(out)


def bootstrap_tpr(df: pd.DataFrame, cells: list[tuple[str, str]], n_boot: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Compute the TPR of every group and step in each bootstrap resample of the posts.

    :param df: [pd.DataFrame] Per-post predictions of chain_predictions.
    :param cells: [list] (group, step) pairs.
    :param n_boot: [int] Resamples.
    :param rng: [np.random.Generator] Random generator.
    :return: [np.ndarray] Resamples x cells.
    """
    num, den = [], []
    for g, step in cells:
        pred, y, pop = step_masks(df, g)[step]
        num.append(pred & y & pop)
        den.append(y & pop)
    return bootstrap_rate(np.array(num, dtype=np.float32).T, np.array(den, dtype=np.float32).T, n_boot, rng)


def point_table(df: pd.DataFrame, name: str, lang: str, steps, n_boot: int,
                rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute the TPR and FPR of every group at the given steps, with a bootstrap interval on the TPR.

    :param df: [pd.DataFrame] Per-post predictions of chain_predictions.
    :param name: [str] Benchmark name.
    :param lang: [str] Benchmark language.
    :param steps: [iterable] Steps to keep, among STEPS.
    :param n_boot: [int] Bootstrap resamples.
    :param rng: [np.random.Generator] Random generator.
    :return: [tuple] One row per group and step, and the resampled TPRs (resamples x rows).
    """
    pt = pd.DataFrame(point_rows(df, name, lang))
    pt = pt[pt["step"].isin(steps)].reset_index(drop=True)
    boot = bootstrap_tpr(df, list(zip(pt["group"], pt["step"])), n_boot, rng)
    pt["tpr_lo"], pt["tpr_hi"] = np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0)
    return pt, boot


def gap_summary(pt: pd.DataFrame, boot: np.ndarray, steps, key: dict,
                min_positives: int = MIN_POSITIVES) -> list[dict]:
    """Summarise each step over the groups with enough true cases: best-worst TPR gap and worst/best
    ratio, with bootstrap intervals.

    :param pt: [pd.DataFrame] Rows of point_table.
    :param boot: [np.ndarray] Resampled TPRs of point_table.
    :param steps: [iterable] Steps to summarise, among STEPS.
    :param key: [dict] Columns that open every row, such as the benchmark.
    :param min_positives: [int] True cases a group needs.
    :return: [list] One row per step.
    """
    gaps = []
    for step in steps:
        ok = pt[(pt["step"] == step) & (pt["positives"] >= min_positives)]
        if len(ok) < 2:
            continue
        idx = ok.index.to_numpy()
        gb = np.nanmax(boot[:, idx], 1) - np.nanmin(boot[:, idx], 1)
        # Worst-served over best-served group: 1 is parity, and it reads as a percentage.
        with np.errstate(invalid="ignore", divide="ignore"):
            rb = np.nanmin(boot[:, idx], 1) / np.nanmax(boot[:, idx], 1)
        gaps.append({**key, "step": step, "groups": len(ok),
                     "tpr_min": ok["tpr"].min(), "tpr_max": ok["tpr"].max(),
                     "fpr_min": ok["fpr"].min(), "fpr_max": ok["fpr"].max(),
                     "tpr_gap": ok["tpr"].max() - ok["tpr"].min(),
                     "tpr_gap_lo": np.percentile(gb, 2.5), "tpr_gap_hi": np.percentile(gb, 97.5),
                     "tpr_ratio": ok["tpr"].min() / ok["tpr"].max(),
                     "tpr_ratio_lo": np.nanpercentile(rb, 2.5), "tpr_ratio_hi": np.nanpercentile(rb, 97.5),
                     "worst_group": ok.loc[ok["tpr"].idxmin(), "group"]})
    return gaps


def eligible_groups(d: pd.DataFrame) -> list[str]:
    """Return the groups of a predictions table with enough hateful posts naming them.

    :param d: [pd.DataFrame] Per-post predictions of chain_predictions.
    :return: [list] Groups.
    """
    groups = [c[5:] for c in d.columns if c.startswith("true_")]
    return [g for g in groups if (d["hate"] & d[f"true_{g}"]).sum() >= MIN_POSITIVES]


def group_rates(d: pd.DataFrame, flag: np.ndarray, groups: list[str]) -> tuple[dict, dict]:
    """Compute, per group, the end-to-end share of hateful posts naming it that are counted (TPR) and
    of non-hateful posts naming it that are counted anyway (FPR). A post counts if stage 2 names the
    group and the stage-3 flag is set. Both denominators are all the posts that truly name the group
    (hateful for the TPR, non-hateful for the FPR), whatever stage 2 decided: the FPR is not
    conditioned on stage 2 selecting the post.

    :param d: [pd.DataFrame] Per-post predictions of chain_predictions.
    :param flag: [np.ndarray] Stage-3 decision per post.
    :param groups: [list] Groups to measure.
    :return: [tuple] TPR and FPR of each group.
    """
    tpr, fpr = {}, {}
    for g in groups:
        counted = d[f"pred_{g}"] & flag
        tpr[g] = counted[d["hate"] & d[f"true_{g}"]].mean()
        fpr[g] = counted[~d["hate"] & d[f"true_{g}"]].mean()
    return tpr, fpr


def parity(rate: dict) -> tuple[float, str, str]:
    """Return the worst over the best rate, with the worst and the best group.

    :param rate: [dict] Rate of each group.
    :return: [tuple] Ratio, worst group and best group.
    """
    worst, best = min(rate, key=rate.get), max(rate, key=rate.get)
    return rate[worst] / rate[best], worst, best


def load_hatexplain_test(hatexplain: str, divisions: str) -> tuple:
    """Load HateXplain test with the target rule stage 2 was trained with (majority of annotators).

    :param hatexplain: [str] HateXplain dataset json.
    :param divisions: [str] Json of the post ids of each split.
    :return: [tuple] Name, language, texts, gold groups, gold hate.
    """
    data = json.load(open(hatexplain))
    texts, hate, targets = [], [], []
    for pid in json.load(open(divisions))["test"]:
        r = data.get(pid)
        if not r:
            continue
        labs = pd.Series([a["label"] for a in r["annotators"]]).value_counts()
        if labs.iat[0] < 2:
            continue
        texts.append(" ".join(r["post_tokens"]))
        hate.append(labs.index[0] == "hatespeech")
        targets.append({TARGET_MAP[t] for t in majority_targets(r, 2) if t in TARGET_MAP})
    truth = pd.DataFrame({g: [g in t for t in targets] for g in GROUPS})
    return "HateXplain test", "en", texts, truth, np.array(hate)


def load_mhs(mhs: str) -> tuple:
    """Load Measuring Hate Speech. Group = at least half the annotators name it (the rule of
    evaluate_on_mhs.py); hate = mean score >= 1.5 of 0-2, not hate < 0.5, the disagreement band in
    between dropped (the rule of stage3_hate/benchmarks/external_benchmarks.py).

    :param mhs: [str] Parquet of the annotations.
    :return: [tuple] Name, language, texts, gold groups, gold hate.
    """
    c = mhs_comments(mhs, {"hs": "hatespeech"})
    c = c[(c["hs"] >= 1.5) | (c["hs"] < 0.5)].reset_index(drop=True)
    truth = pd.DataFrame({g: (c[g] >= 0.5).to_numpy() for g in MHS_MAP})
    return "Measuring Hate Speech", "en", c["text"].astype(str).tolist(), truth, (c["hs"] >= 1.5).to_numpy()


def load_mlma(path: str, name: str, lang: str) -> tuple:
    """Load MLMA, one group per row; hate by the same projection stage 3 was trained with.

    :param path: [str] Csv of one language.
    :param name: [str] Benchmark name.
    :param lang: [str] Language code.
    :return: [tuple] Name, language, texts, gold groups, gold hate.
    """
    d = pd.read_csv(path)
    d["cls"] = [ar_mlma_class(v) for v in d["sentiment"]]
    d = d[d["cls"].notna()].reset_index(drop=True)
    mapped = d["group"].map(MLMA_MAP)
    truth = pd.DataFrame({g: (mapped == g).to_numpy() for g in GROUPS})
    return name, lang, d["tweet"].astype(str).tolist(), truth, (d["cls"] == 2).to_numpy()


def load_hatecheck_benchmark(hatecheck_dir: str, lang: str, name: str) -> tuple:
    """Load (Multilingual) HateCheck: one identity per case, cases without one stay as negatives.

    :param hatecheck_dir: [str] Folder with one csv per language.
    :param lang: [str] Language code.
    :param name: [str] Benchmark name.
    :return: [tuple] Name, language, texts, gold groups, gold hate.
    """
    d = load_hatecheck(hatecheck_dir, lang)
    truth = pd.DataFrame({g: (d["group"] == g).to_numpy() for g in GROUPS})
    return name, lang, d["test_case"].astype(str).tolist(), truth, d["hate"].to_numpy()


def load_benchmarks(hatexplain: str, divisions: str, mhs: str, mlma_fr: str) -> list[tuple]:
    """Load the three benchmarks annotated for both target and hate.

    :param hatexplain: [str] HateXplain dataset json.
    :param divisions: [str] Json of the HateXplain splits.
    :param mhs: [str] Measuring Hate Speech parquet.
    :param mlma_fr: [str] MLMA French csv.
    :return: [list] (name, language, texts, gold groups, gold hate) per benchmark.
    """
    return [load_hatexplain_test(hatexplain, divisions), load_mhs(mhs), load_mlma(mlma_fr, "MLMA French", "fr")]


def load_all_benchmarks(args) -> list[tuple]:
    """Load the eight benchmarks of BENCHMARKS, in its order.

    :param args: [argparse.Namespace] The paths hatexplain, divisions, mhs, mlma_fr, mlma_ar and hatecheck_dir.
    :return: [list] (name, language, texts, gold groups, gold hate) per benchmark.
    """
    benches = (load_benchmarks(args.hatexplain, args.divisions, args.mhs, args.mlma_fr)
               + [load_hatecheck_benchmark(args.hatecheck_dir, lang, name) for lang, name in HATECHECK.items()]
               + [load_mlma(args.mlma_ar, "MLMA Arabic", "ar")])
    assert [(b[0], b[1]) for b in benches] == list(BENCHMARKS.items())
    return benches


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hatexplain", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--mhs", default="resources/measuring_hate_speech/mhs.parquet")
    ap.add_argument("--mlma-fr", default="resources/hatexplain/fr_mlma.csv")
    ap.add_argument("--mlma-ar", default="resources/hatexplain/ar_mlma.csv")
    ap.add_argument("--hatecheck-dir", default="resources/hatecheck")
    ap.add_argument("--hate-model", default="results/models/xlmr_hate_v5ens", help="Stage-3 model or ensemble folder.")
    ap.add_argument("--min-positives", type=int, default=MIN_POSITIVES,
                    help="True cases a group needs before its TPR enters the gap.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/classification_fairness/chain_fairness.csv")
    ap.add_argument("--pred-dir", default="results/classification_fairness/chain_predictions",
                    help="Where the per-post scores of every benchmark go, read by the other scripts of the folder.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows, gaps = [], []
    Path(args.pred_dir).mkdir(parents=True, exist_ok=True)
    for name, lang, texts, truth, hate in load_all_benchmarks(args):
        scores = score_posts(texts, truth, hate, args.hate_model, lang, args.batch_size)
        scores.to_parquet(prediction_path(args.pred_dir, name))
        print(f"{name}: {len(scores):,} posts, {int(scores['hate'].sum()):,} hateful")
        if name in ("HateXplain test", "Measuring Hate Speech", "MLMA French"):
            pt, boot = point_table(chain_predictions(scores, args.hate_model, lang), name, lang, STEPS, args.n_boot,
                                   rng)
            rows.append(pt)
            gaps += gap_summary(pt, boot, STEPS, {"benchmark": name}, args.min_positives)

    t = pd.concat(rows, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    gap = pd.DataFrame(gaps)
    gap.to_csv(args.out.replace(".csv", "_gap.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n" + t.round(3).to_string(index=False))
    print(f"\n=== gap between best- and worst-served group, per step (groups with >= "
          f"{args.min_positives} true cases), 95% bootstrap interval ===\n" + gap.round(3).to_string(index=False))
    print(f"\n-> {args.out}, _gap.csv; per-post scores in {args.pred_dir}/")


if __name__ == "__main__":
    main()

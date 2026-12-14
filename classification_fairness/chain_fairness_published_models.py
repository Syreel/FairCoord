"""Repeat the chain fairness check with published hate models in place of stage 3, and on HateCheck in four languages.
Usage: python classification_fairness/chain_fairness_published_models.py   (after chain_fairness.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# chain_fairness first: it puts the stage folders on the import path.
from chain_fairness import (HATECHECK, MIN_POSITIVES, ONE_STEP, OURS, PUBLISHED, STEPS, auc, gap_summary,
                            load_chain_predictions, load_hatecheck_benchmark, load_hatexplain_test, load_mhs,
                            point_table, published_probabilities, published_scores)
from ensemble_model import class_index
from target_model import REPORTABLE

# Hub id -> (display name, benchmarks it never saw in training, positive class), training data as each paper reports.
HATE_MODELS = {"Hate-speech-CNERG/bert-base-uncased-hatexplain":
          ("BERT-HateXplain", ("HateXplain test", "Measuring Hate Speech"), "hate speech"),
          "facebook/roberta-hate-speech-dynabench-r4-target":
          ("RoBERTa Dynabench R4", ("HateXplain test", "Measuring Hate Speech"), "hate")}
# Classes of the single-step model (ONE_STEP): broader than the groups, and hate_religion counts for both Muslims
# and jews, which favours it.
ONE_STEP_MAP = {"hate_gender": ["women"], "hate_race": ["black people"], "hate_sexuality": ["gay people"],
                "hate_religion": ["Muslims", "jews"], "hate_origin": ["immigrants"]}


def summarise(df: pd.DataFrame, bench: str, model: str, steps: tuple, args, rng,
              lang: str = "en") -> tuple[list, list]:
    """Measure a model's chain on a benchmark: per-group rates with bootstrap intervals and the AUC of
    its hate score among the posts naming each group, then the gaps of gap_summary.

    :param df: [pd.DataFrame] Per-post predictions.
    :param bench: [str] Benchmark name.
    :param model: [str] Model label.
    :param steps: [tuple] Steps to measure, among STEPS.
    :param args: [argparse.Namespace] The values n_boot and min_positives.
    :param rng: [np.random.Generator] Random generator.
    :param lang: [str] Benchmark language.
    :return: [tuple] Per-group rows and per-step gap rows.
    """
    pt, boot = point_table(df, bench, lang, steps, args.n_boot, rng)
    pt.insert(0, "model", model)
    pt.insert(pt.columns.get_loc("tpr_lo"), "auc_among_posts_naming_g",
              [auc(df.loc[df[f"true_{g}"], "p_hate"].to_numpy(), df.loc[df[f"true_{g}"], "hate"].to_numpy())
               for g in pt["group"]])
    return pt.to_dict("records"), gap_summary(pt, boot, steps, {"model": model, "benchmark": bench},
                                              args.min_positives)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hatexplain", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--mhs", default="resources/measuring_hate_speech/mhs.parquet")
    ap.add_argument("--pred-dir", default="results/classification_fairness/chain_predictions",
                    help="Per-post scores of chain_fairness.py: the stage-2 and stage-3 models.")
    ap.add_argument("--min-positives", type=int, default=MIN_POSITIVES)
    ap.add_argument("--hatecheck-dir", default="resources/hatecheck")
    ap.add_argument("--hate-model", default="results/models/xlmr_hate_v5ens", help="Stage-3 model or ensemble folder.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/classification_fairness/chain_fairness_published_models.csv")
    args = ap.parse_args()

    benches = {b[0]: b for b in (load_hatexplain_test(args.hatexplain, args.divisions), load_mhs(args.mhs))}
    ours = {name: load_chain_predictions(args.pred_dir, name, args.hate_model) for name in benches}
    ours_label = OURS.format(Path(args.hate_model).name)
    rng = np.random.default_rng(args.seed)
    rows, gaps = [], []

    for name, df in ours.items():
        r, g = summarise(df, name, ours_label, STEPS, args, rng)
        rows += r
        gaps += g

    for model_id, (label, clean, positive) in HATE_MODELS.items():
        for name in clean:
            pb, config = published_probabilities(benches[name][2], model_id, args.batch_size)
            hi = class_index(config, positive)
            # The target decision stays; only the hate decision changes.
            df = ours[name].copy()
            df["p_hate"] = pb[:, hi]
            df["flag"] = pb.argmax(1) == hi
            r, g = summarise(df, name, label, STEPS, args, rng)
            rows += r
            gaps += g
            print(f"{label} on {name}: done")

    # One-step model: its own group and hate decision replace both stages, so only the chain step exists.
    # Hate = the most probable class is a hate class; the group is that class.
    name = "HateXplain test"
    pb, config = published_probabilities(benches[name][2], ONE_STEP, args.batch_size)
    df = ours[name].copy()
    df["p_hate"] = 1 - pb[:, class_index(config, "not_hate")]
    top = np.array([config.id2label[i] for i in pb.argmax(1)])
    df["flag"] = top != "not_hate"
    for g in REPORTABLE:
        df[f"pred_{g}"] = [g in ONE_STEP_MAP.get(t, []) for t in top]
    r, g = summarise(df, name, "Twitter-RoBERTa large, SuperTweetEval (one step)", (STEPS[2],), args, rng)
    rows += r
    gaps += g

    # (Multilingual) HateCheck with the stage-2 model of each language. Stage 3 never saw these files. Stage 2 did
    # outside English (MHC trains the es/ar/fr models), so there it is near-perfect and the chain measures what
    # stage 3 removes on top of it: a lower bound on the real loss.
    for lang, saved in HATECHECK.items():
        name = "HateCheck English" if lang == "en" else f"MHC {lang}"
        texts = load_hatecheck_benchmark(args.hatecheck_dir, lang, name)[2]
        # Stage 2 and stage 3 from the saved scores, at their thresholds; the published models in place of stage 3.
        base = load_chain_predictions(args.pred_dir, saved, args.hate_model)
        hate_models = [(ours_label, None)] + [(label, (hub, pos)) for label, hub, pos in PUBLISHED[lang]]
        for label, hub in hate_models:
            df = base.copy()
            if hub is not None:
                df["p_hate"], df["flag"] = published_scores(texts, *hub, args.batch_size)
            r, g = summarise(df, name, label, STEPS, args, rng, lang)
            rows += r
            gaps += g
            print(f"{label} on {name}: done")

    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    gap = pd.DataFrame(gaps, columns=["model", "benchmark", "step", "groups", "tpr_min", "tpr_max", "tpr_gap",
                                      "tpr_gap_lo", "tpr_gap_hi", "tpr_ratio", "tpr_ratio_lo", "tpr_ratio_hi",
                                      "fpr_max", "worst_group"])
    gap.to_csv(args.out.replace(".csv", "_gap.csv"), index=False)
    pd.set_option("display.width", 220)
    cols = ["model", "benchmark", "group", "step", "tpr", "tpr_lo", "tpr_hi", "fpr", "positives",
            "auc_among_posts_naming_g"]
    print("\n" + t[cols].round(3).to_string(index=False))
    print("\n=== gap between best- and worst-served group ===\n" + gap.round(3).to_string(index=False))
    print(f"\n-> {args.out}, _gap.csv")


if __name__ == "__main__":
    main()

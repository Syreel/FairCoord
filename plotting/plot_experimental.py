"""Draw the stage-3 figures (literature, thresholds, count on selected posts, instruments) and span faithfulness.
Usage: python plotting/plot_experimental.py [--out-dir figures]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plotting"))
sys.path.insert(0, str(ROOT / "stage1_coordination" / "method"))
import figure_style as fs  # noqa: E402  (installs the shared style)
import matplotlib.pyplot as plt  # noqa: E402
from config import OPERATIONS  # noqa: E402

LANGS = {"en": "English", "es": "Spanish", "ar": "Arabic", "fr": "French"}   # drawing order
SHAPLEY_BLUE = "#7FA8C9"  # the Shapley bars of the faithfulness figure
ENSEMBLE_BLUE = plt.get_cmap(fs.SEQ_SHARE)(0.85)   # the darkest blue of the stage-3 figures, the ensemble
# Published average precision (%) on HateDay of Llama 3.1 8B, Aya 23 8B, the best open-source model and Perspective
# (identity attack).
PUBLISHED_AP = {"ar": (1.2, 2.0, 5.8, 10.2), "en": (4.6, 3.5, 9.0, 10.1),
                "fr": (7.3, 5.3, 16.0, 37.7), "es": (7.2, 7.6, 11.6, 34.1)}
# Hateful share (%) of the 30,000 random HateDay posts of each language: `hateful` of cv_thresholds.csv / 300.
PREVALENCE = {"en": .29, "es": .59, "ar": .30, "fr": .73}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Compute the ROC AUC as the Mann-Whitney statistic on average ranks.

    :param y: [np.ndarray] Boolean labels, True for the positive class.
    :param s: [np.ndarray] Scores, higher for the positive class.
    :return: [float] Area under the ROC curve.
    """
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stage3_literature(out: Path) -> None:
    """Draw the average precision of the stage-3 ensemble on HateDay beside the published models.

    :param out: [Path] Output folder.
    """
    ap = pd.read_csv("results/stage3_hate/benchmarks/cv_ap.csv").set_index("partition")
    pub = PUBLISHED_AP
    names = ["Llama 3.1 8B", "Aya 23 8B", "best open-source model", "Perspective (identity attack)"]
    # Hue by family: zero-shot LLMs warm grey, dedicated classifiers orange. Ours is the only blue, the dark one it
    # has in the other stage-3 figures.
    colours = ["#CFCBC4", "#8A857D", "#F2BE85", "#C8692E"]
    langs = list(LANGS)
    x, w = np.arange(len(langs)), .16
    fig, ax = plt.subplots(figsize=fs.figsize(8, 3.4))
    # Every bar carries its value, a size below the rest of the type so neighbouring labels do not touch.
    value_size = fs.TINY - 3 if fs.BIG else fs.TINY - 1
    for j, (n, c) in enumerate(zip(names, colours)):
        ax.bar(x + (j - 2) * w, [pub[l][j] for l in langs], w, color=c, label=n)
        for i, l in enumerate(langs):
            ax.text(x[i] + (j - 2) * w, pub[l][j] + .8, f"{pub[l][j]:.1f}", ha="center", va="bottom",
                    fontsize=value_size, color="black")
    ours = [ap.loc[l, "ap_oof"] for l in langs]
    ax.bar(x + 2 * w, ours, w, color=ENSEMBLE_BLUE, label="fold models (out-of-fold)")
    for i, v in enumerate(ours):
        ax.text(x[i] + 2 * w, v + .8, f"{v:.1f}", ha="center", va="bottom", fontsize=value_size, color="black")
    ax.set_xticks(x, [LANGS[l] for l in langs])
    ax.set_ylabel("Average precision on HateDay (%)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=fs.TINY)
    ax.set_ylim(0, 42)
    ax.grid(axis="y")
    fs.save(fig, out / "stage3_hateday_literature.png",
            title="Stage 3 on representative data, against the models evaluated by the authors of HateDay",
            note="Average precision on the random sample of HateDay. Published values: Tonneau et al. (2025), Table 2, "
                 "column HD. Ours: out-of-fold scores of the five fold models that form the ensemble, every tweet "
                 "scored by a model that never saw it. The comparison is not like for like: our models were trained on the other four "
                 "fifths of HateDay, theirs never saw it. Source: results/stage3_hate/benchmarks/cv_ap.csv.")


def stage3_thresholds(out: Path) -> None:
    """Draw the calibrated thresholds of the ensemble members with their intervals, and the precision at them.

    :param out: [Path] Output folder.
    """
    t = pd.read_csv("results/stage3_hate/benchmarks/cv_thresholds.csv").set_index("language")
    langs = list(LANGS)
    y = np.arange(len(langs))
    fig, axes = plt.subplots(1, 2, figsize=fs.figsize(8.5, 2.8))
    blue = ENSEMBLE_BLUE
    ax = axes[0]
    for i, l in enumerate(langs):
        r = t.loc[l]
        ax.errorbar(r.threshold_oof, i, xerr=[[r.threshold_oof - r.oof_lo], [r.oof_hi - r.threshold_oof]],
                    fmt="o", color=blue, capsize=fs.lw(3), ms=fs.lw(6), elinewidth=fs.lw(1.5), capthick=fs.lw(1.5))
    ax.set_yticks(y, [f"{LANGS[l]} ({int(t.loc[l, 'hateful'])} hateful)" for l in langs])
    ax.invert_yaxis()
    ax.set_xlabel("Threshold on p(hateful), with 95% bootstrap interval")
    ax.grid(axis="x")
    ax = axes[1]
    prev = PREVALENCE
    for l in langs:
        ax.scatter(prev[l], 100 * t.loc[l, "precision_at_threshold"], color=blue, s=fs.lw(6) ** 2)
        ax.annotate(LANGS[l], (prev[l], 100 * t.loc[l, "precision_at_threshold"]), xytext=(fs.lw(5), fs.lw(-3)),
                    textcoords="offset points", fontsize=fs.TINY, va="center")
    ax.set_xlabel("Hateful posts in the random sample (%)")
    ax.set_ylabel("Precision = recall (%)")
    ax.set_xlim(0.2, 0.85)
    ax.set_ylim(20, 45)
    ax.grid()
    fs.save(fig, out / "stage3_thresholds.png",
            title="Stage-3 thresholds at the calibrated count, and the precision they reach",
            note="Left: per-language threshold at which the model flags as many posts as are hateful, with a 95% "
                 "bootstrap interval over tweets, from the out-of-fold scores of the five fold models, the "
                 "members of the ensemble. Right: at the calibrated count precision equals "
                 "recall, and it follows how rare hate is in each language. 30,000 posts per language. "
                 "Source: results/stage3_hate/benchmarks/cv_thresholds.csv.")


def stage3_selected(out: Path) -> None:
    """Draw flagged against truly hateful posts on the HateDay posts stage 2 selects, per language.

    :param out: [Path] Output folder.
    """
    c = pd.read_csv("results/stage3_hate/cross_validation/calibrated_count_on_selected.csv")
    c = c[c.subset == "selected by stage 2"].set_index("language")
    langs = list(LANGS)
    fig, ax = plt.subplots(figsize=fs.figsize(5.5, 2.6))
    blue = ENSEMBLE_BLUE
    for i, l in enumerate(langs):
        r = c.loc[l]
        ax.errorbar(r.flagged_over_true, i, xerr=[[r.flagged_over_true - r.ratio_lo], [r.ratio_hi - r.flagged_over_true]],
                    fmt="o", color=blue, capsize=fs.lw(3), ms=fs.lw(6), elinewidth=fs.lw(1.5), capthick=fs.lw(1.5))
        ax.text(r.ratio_hi + .03, i, f"{int(r.flagged)} flagged / {int(r.true_hate)} hateful", va="center",
                fontsize=fs.TINY)
    ax.axvline(1, color=fs.BLACK, ls="--", lw=fs.lw(0.8))
    ax.set_yticks(range(len(langs)), [LANGS[l] for l in langs])
    ax.invert_yaxis()
    ax.set_xlim(0.2, 2.6)
    ax.set_xlabel("Predicted / annotated hateful posts")
    ax.grid(axis="x")
    fs.save(fig, out / "stage3_count_on_selected.png",
            title="Does the calibrated count hold on the posts stage 2 selects?",
            note="Stage 2 applied to the random sample of HateDay, as to the operations; among the posts it selects, "
                 "the number flagged by stage 3 against the number labeled hateful by the annotators, with a 95% "
                 "bootstrap interval. The dashed line is a correct count. French overcounts (interval above 1), Arabic "
                 "tends to undercount. Source: results/stage3_hate/cross_validation/calibrated_count_on_selected.csv.")


def span_faithfulness(out: Path) -> None:
    """Draw the comprehensiveness of the Shapley spans against random words, per operation and language.

    :param out: [Path] Output folder.
    """
    rows = []
    for k in OPERATIONS:
        f = pd.read_csv(f"results/stage4_analysis/explainability/csv/{k}_full_span_faithfulness.csv")
        for r in f[f.n_posts >= 20].itertuples():
            rows.append((k, LANGS[r.language], r.comprehensiveness, r.comprehensiveness_random, r.n_posts))
    d = pd.DataFrame(rows, columns=["op", "unit", "shap", "rand", "n"])
    x, w = np.arange(len(d)), .38
    fig, ax = plt.subplots(figsize=fs.figsize(9, 3))
    ax.bar(x - w / 2, d.shap, w, color=SHAPLEY_BLUE, label="words chosen by Shapley values")
    ax.bar(x + w / 2, d.rand, w, color=fs.FAINT, label="as many random words")
    for i, n in enumerate(d.n):
        ax.text(x[i], d.shap[i] + .02, f"{n:,}", ha="center", fontsize=fs.TINY, color=fs.MUTED)
    ax.set_xticks(x, d.unit, fontsize=fs.TINY, rotation=35, ha="right", rotation_mode="anchor")
    # The operation once, above the middle of its languages, with a separator between operations.
    shown = {"venezuela1": "venezuela", "iran1": "iran"}
    for op, idx in d.groupby("op", sort=False).groups.items():
        ax.text(np.mean(x[idx]), 1.02, shown.get(op, op), transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=fs.TINY)
        if idx[0] > 0:
            ax.axvline(x[idx[0]] - 0.5, ymin=0, ymax=1, color=fs.MUTED, lw=fs.lw(0.8))
    # No margin at the sides, so each section runs from separator to separator and its name sits in the middle.
    ax.set_xlim(-0.5, len(d) - 0.5)
    ax.set_ylabel("Comprehensiveness")
    ax.set_ylim(0, 0.95)
    ax.legend(fontsize=fs.TINY, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.grid(axis="y")
    fs.save(fig, out / "explainability_faithfulness.png",
            title="Faithfulness of the word attributions on the operations, by language",
            note="Comprehensiveness (DeYoung et al. 2020): the drop in p(hateful) when the most important words are "
                 "removed, against removing as many random words from the same posts. The only check possible "
                 "outside English, where no human rationales exist. Number of hateful posts above each pair; units "
                 "with fewer than 20 posts are left out. Source: results/stage4_analysis/explainability/csv/*_span_faithfulness.csv.")


def stage3_instruments(out: Path) -> None:
    """Draw the AUC on Davidson, hateful against merely offensive, of the hate instruments that were tried.

    :param out: [Path] Output folder.
    """
    dv = pd.read_csv("results/stage3_hate/discarded/davidson_headtohead.csv")
    hate, off = (dv["class"] == 0).to_numpy(), (dv["class"] == 1).to_numpy()
    m = hate | off
    y = hate[m]
    s = dv[m]
    comb = pd.concat([s["hx_hate_speech"].rank(pct=True), s["dtx_identity_attack"].rank(pct=True)], axis=1).max(axis=1)
    cur = pd.read_csv("results/stage3_hate/benchmarks/davidson_by_model.csv").set_index("model")["auc_hate_vs_offensive"]
    ens = pd.read_csv("results/stage3_hate/ensemble/davidson.csv").set_index("model")["auc_hate_vs_offensive"]
    rows = [("Detoxify, toxicity", auc(y, s["dtx_toxicity"].to_numpy()), "discarded"),
            ("Twitter-RoBERTa, SuperTweetEval", cur["Twitter-RoBERTa large, SuperTweetEval"], "comparison"),
            ("Detoxify, identity attack", auc(y, s["dtx_identity_attack"].to_numpy()), "discarded"),
            ("BERT-HateXplain", auc(y, s["hx_hate_speech"].to_numpy()), "discarded"),
            ("XLM-R, HateXplain only", cur["xlmr_hate (HateXplain only)"], "discarded"),
            ("BERT-HateXplain + identity attack", auc(y, comb.to_numpy()), "discarded"),
            ("XLM-R + HateDay, single refit model", ens["xlmr_hate_v5cv"], "replaced"),
            ("XLM-R + HateDay, ensemble (in use)", ens["xlmr_hate_v5ens"], "adopted")]
    d = pd.DataFrame(rows, columns=["model", "auc", "status"])
    # One shade per family of instrument: the two Detoxify outputs share one, as do BERT-HateXplain alone and combined.
    blues = plt.get_cmap(fs.SEQ_SHARE)   # pastel scale of blue, as in the heatmaps; the ensemble darkest
    family = {"Twitter-RoBERTa": blues(0.15), "Detoxify": blues(0.28), "BERT-HateXplain": blues(0.41),
              "XLM-R, HateXplain": blues(0.54), "XLM-R + HateDay, single": blues(0.67),
              "XLM-R + HateDay, ensemble": blues(0.85)}
    colour_of = [next(c for k, c in family.items() if m.startswith(k)) for m in d.model]
    fig, ax = plt.subplots(figsize=fs.figsize(6.3, 3.2))
    ax.barh(d.model, d.auc, color=colour_of)
    for i, v in enumerate(d.auc):
        ax.text(v + .005, i, f"{v:.3f}", va="center", fontsize=fs.TINY)
    ax.axvline(.5, color=fs.BLACK, ls="--", lw=fs.lw(0.8))
    ax.set_xlim(.45, .9)
    ax.set_xlabel("AUC, hateful against merely offensive (Davidson et al. 2017)")
    ax.grid(axis="x")
    fs.save(fig, out / "stage3_instruments.png",
            title="Telling hate from mere offense: the stage-3 instruments that were tried",
            note="Area under the ROC curve on the tweets of Davidson et al. (2017) labeled hateful or offensive: how "
                 "well each instrument ranks hate above vulgarity, 0.5 being chance. A toxicity score is close to "
                 "chance, which is why stage 3 has three classes. The combination takes the higher percentile rank "
                 "of BERT-HateXplain and identity attack. Davidson is not in the training data of any model shown. "
                 "Sources: results/stage3_hate/discarded/davidson_headtohead.csv, "
                 "results/stage3_hate/benchmarks/davidson_by_model.csv, results/stage3_hate/ensemble/davidson.csv.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()
    out = Path(args.out_dir)
    for f in (stage3_literature, stage3_thresholds, stage3_selected, span_faithfulness, stage3_instruments):
        f(out)


if __name__ == "__main__":
    main()

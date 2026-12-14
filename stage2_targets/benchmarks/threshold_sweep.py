"""Sweep the stage-2 threshold in French and Arabic: F1 on MLMA against the share of the posts of an operation selected.
Usage: python stage2_targets/benchmarks/threshold_sweep.py [--from-csv]   (the csvs and fr_target_mlma.csv; --from-csv: figures)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plotting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
# Imported first: it selects the non-interactive backend and installs the shared rcParams.
import figure_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from target_model import GROUPS, MLMA_MAP, f1, load_thresholds, predict, prob_column  # noqa: E402

DECLARED = 0.50
STEPS = np.round(np.arange(0.05, 0.96, 0.05), 2)
AT = list(STEPS).index(DECLARED)
# Per language: the annotated corpus, the model that reads it, an operation whose stage-2 probabilities are on disk,
# for the selection curve, and the file, next to --out-csv, of the AUC per group on the annotated corpus, if wanted.
SETUP = {
    "fr": {"mlma": "resources/hatexplain/fr_mlma.csv", "model": "xlmr_target_fr",
           "corpus": "results/stage2_targets/iran1_full.csv", "corpus_name": "iran1",
           "auc_out": "fr_target_mlma.csv"},
    "ar": {"mlma": "resources/hatexplain/ar_mlma.csv", "model": "xlmr_target_ar",
           "corpus": "results/stage2_targets/uae_full.csv", "corpus_name": "uae"},
}


def auc_per_group(mapped: pd.Series, probs: np.ndarray, min_positives: int) -> pd.DataFrame:
    """Compute the AUC of each group's probability against the annotated group, with average ranks for ties.

    :param mapped: [pd.Series] annotated group of each post, in the order of the rows of probs.
    :param probs: [np.ndarray] probability of each group (columns in the order of GROUPS) for each post.
    :param min_positives: [int] fewest annotated posts for a group to get an AUC (NaN below it).
    :return: [pd.DataFrame] columns group, positives, auc (rounded to three decimals).
    """
    rows = []
    for g in GROUPS:
        y = (mapped == g).to_numpy()
        if y.sum() < min_positives:
            rows.append({"group": g, "positives": int(y.sum()), "auc": np.nan}); continue
        r = pd.Series(probs[:, GROUPS.index(g)]).rank().to_numpy()
        auc = (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
        rows.append({"group": g, "positives": int(y.sum()), "auc": round(float(auc), 3)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--languages", nargs="+", default=list(SETUP))
    ap.add_argument("--models-dir", default="results/models")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--min-positives", type=int, default=10)
    ap.add_argument("--out-csv", default="results/stage2_targets/benchmarks/threshold_sweep.csv")
    ap.add_argument("--out", default="figures/stage2_threshold_sweep.png")
    ap.add_argument("--from-csv", action="store_true",
                    help="Draw the figures from --out-csv (no model is run); without it, only the csv is written.")
    args = ap.parse_args()

    rows, curves = [], {}
    if args.from_csv:
        t = pd.read_csv(args.out_csv)
        for lang in args.languages:
            d = t[t["language"] == lang].sort_values("threshold")
            groups = [g for g in GROUPS if f"f1_{g}" in d and d[f"f1_{g}"].notna().all()]
            curves[lang] = {"macro": d["macro_f1_mlma"].to_numpy(), "selected": d["corpus_selected_pct"].to_numpy(),
                            "per_group": {g: d[f"f1_{g}"].to_numpy() for g in groups},
                            "n_mlma": int(d["mlma_rows"].iloc[0]), "corpus": d["corpus"].iloc[0], "groups": groups}
    for lang in ([] if args.from_csv else args.languages):
        s = SETUP[lang]
        d = pd.read_csv(s["mlma"])
        d["mapped"] = d["group"].astype(str).str.strip().str.lower().map(MLMA_MAP)
        d = d[d["mapped"].notna()].copy()
        probs = predict(d["tweet"].astype(str).tolist(), Path(args.models_dir) / s["model"], args.batch_size)
        if "auc_out" in s:
            auc = auc_per_group(d["mapped"], probs, args.min_positives)
            print(f"{lang}, MLMA: AUC per group\n{auc.to_string(index=False)}")
            Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
            auc.to_csv(Path(args.out_csv).with_name(s["auc_out"]), index=False)
        groups = [g for g in GROUPS if (d["mapped"] == g).sum() >= args.min_positives]
        per_group = {}
        for g in groups:
            gold = (d["mapped"] == g).to_numpy()
            per_group[g] = np.array([f1(gold, probs[:, GROUPS.index(g)] >= t) for t in STEPS])
        macro = np.mean([per_group[g] for g in groups], axis=0)

        # What the same threshold selects in the operation, from the saved stage-2 probabilities.
        cols = [prob_column(g) for g in GROUPS]
        c = pd.read_csv(s["corpus"], usecols=["language"] + cols, low_memory=False)
        top = c.loc[c["language"] == lang, cols].to_numpy().max(axis=1)
        selected = np.array([(top >= t).mean() * 100 for t in STEPS])

        thr = load_thresholds(Path(args.models_dir) / s["model"])
        for i, t in enumerate(STEPS):
            rows.append({"language": lang, "threshold": t, "macro_f1_mlma": macro[i],
                         "corpus_selected_pct": selected[i], "mlma_rows": len(d),
                         "corpus": s["corpus_name"],
                         **{f"f1_{g}": per_group[g][i] for g in groups}})
        print(f"{lang}: macro F1 at {DECLARED} = {macro[AT]:.3f}, best {macro.max():.3f} at "
              f"{STEPS[macro.argmax()]:.2f} ({macro[AT] / macro.max():.0%} of it); that best "
              f"threshold would select {selected[macro.argmax()]:.1f}% of {s['corpus_name']}'s "
              f"{lang} posts against {selected[AT]:.1f}% at {DECLARED}. In use: "
              f"{'all 0.50' if set(thr.values()) == {0.5} else thr}")

    if not args.from_csv:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out_csv, index=False)
        return

    # One figure per language, to sit side by side as subfigures (half the text width each).
    for lang, cv in curves.items():
        fig, ax = plt.subplots(figsize=fs.figsize(6.0, 5.0, share=0.5), layout="constrained")
        for k, g in enumerate(cv["groups"]):
            ax.plot(STEPS, cv["per_group"][g], color=fs.FAINT, linewidth=fs.lw(1), zorder=1,
                    label="per-group f1-score" if k == 0 else None)
        ax.plot(STEPS, cv["macro"], color=fs.BLUE, linewidth=fs.lw(2.4), marker="o", markersize=fs.lw(3.5),
                label="mean f1-score", zorder=3)
        ax.axvline(DECLARED, color=fs.MUTED, linewidth=fs.lw(1.6), linestyle="--", zorder=2,
                   label=f"declared threshold ({DECLARED:.2f})")
        # The threshold of the best mean f1-score, written above its line; at the first step it is drawn just inside.
        best = int(cv["macro"].argmax())
        xb = max(STEPS[best], 0.05 + 0.012)
        # Light blue, of the f1 family: vermillion is the selected-posts axis.
        ax.axvline(xb, color=fs.SKY, linewidth=fs.lw(1.6), linestyle="--", zorder=2,
                   label=f"best mean f1-score ({cv['macro'][best]:.2f})")
        ax.text(xb, 1.01, f"{STEPS[best]:.2f}", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", color=fs.SKY)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(0.05, 0.95)
        ax.set_xlabel("Target-detection threshold")
        ax.set_ylabel("f1-score")
        ax.grid()
        ax2 = ax.twinx()
        ax2.plot(STEPS, cv["selected"], color=fs.VERMILLION, linewidth=fs.lw(2.0), zorder=3,
                 label="selected posts")
        ax2.set_ylabel("Selected posts (%)", color=fs.VERMILLION)
        ax2.tick_params(axis="y", labelcolor=fs.VERMILLION)
        ax2.spines["right"].set_visible(True)
        ax2.set_ylim(0, 100)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(h1 + h2, l1 + l2, loc="outside lower center", ncol=2)
        out = Path(args.out).with_name(f"{cv['corpus']}_{lang}_{Path(args.out).name}")
        fs.save(fig, out,
                note=f"{lang}, {len(cv['groups'])} groups with at least {args.min_positives} positives on MLMA "
                     f"(n = {cv['n_mlma']:,}). Against the stage-2 threshold: f1-score on real annotated text per group "
                     f"(grey) and mean (blue), and the share of {cv['corpus']}'s {lang} posts that the threshold "
                     f"selects (orange). At the declared {DECLARED:.2f}: mean f1-score {cv['macro'][AT]:.2f}, "
                     f"{cv['selected'][AT]:.0f}% selected; the best mean f1-score, {cv['macro'][best]:.2f} at "
                     f"{STEPS[best]:.2f}, would select {cv['selected'][best]:.0f}%.")


if __name__ == "__main__":
    main()

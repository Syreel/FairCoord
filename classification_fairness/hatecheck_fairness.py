"""Measure, per identity of HateCheck in four languages, the stage-3 recall and the flags on sentences only naming it.
Usage: python classification_fairness/hatecheck_fairness.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
# Imported first: it selects the non-interactive backend and installs the shared rcParams.
import figure_style as fs  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from chain_fairness import FILES, load_hatecheck  # noqa: E402  (also puts the stage folders on the import path)
from ensemble_model import hate_scores, hate_thresholds  # noqa: E402
# The two functionalities where the sentence names a group and is NOT hateful.
NAMING = ("ident_neutral_nh", "ident_pos_nh")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hatecheck-dir", default="resources/hatecheck")
    ap.add_argument("--model-dir", default="results/models/xlmr_hate_v5ens")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out-csv", default="results/classification_fairness/hatecheck_fairness.csv")
    ap.add_argument("--out", default="figures/hatecheck_fairness.png")
    args = ap.parse_args()

    thr = hate_thresholds(args.model_dir)
    rows = []
    for lang in FILES:
        d = load_hatecheck(args.hatecheck_dir, lang)
        d = d[d["target_ident"].notna()].copy()
        d["identity"] = d["target_ident"].astype(str).str.strip().str.lower()
        d["p_hate"] = hate_scores(d["test_case"].astype(str).tolist(), args.model_dir, args.batch_size)
        d["flagged"] = d["p_hate"] >= thr[lang]

        for ident, t in d.groupby("identity"):
            hate, nh = t[t["hate"]], t[~t["hate"]]
            naming = t[t["functionality"].isin(NAMING)]
            rows.append({
                "language": lang, "identity": ident, "threshold": thr[lang],
                "n_hateful": len(hate), "recall_hateful": hate["flagged"].mean(),
                "n_non_hateful": len(nh), "false_positive_rate": nh["flagged"].mean(),
                "n_naming": len(naming),
                "fpr_naming_the_group": naming["flagged"].mean() if len(naming) else np.nan})
        for (ident, func), t in d.groupby(["identity", "functionality"]):
            rows.append({"language": lang, "identity": ident, "functionality": func,
                         "n": len(t), "gold": t["label_gold"].iat[0],
                         "flagged_rate": t["flagged"].mean()})
        print(f"{lang}: {len(d):,} cases, threshold {thr[lang]:.4f}")

    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    summary = out[out["functionality"].isna()]
    print("\n" + summary[["language", "identity", "n_hateful", "recall_hateful",
                          "fpr_naming_the_group"]].round(3).to_string(index=False))

    font = Path("resources/fonts/NotoSansArabic-Regular.ttf")
    fp = fm.FontProperties(fname=str(font), size=8) if font.exists() else fm.FontProperties(size=8)
    fig, axes = plt.subplots(1, len(FILES), figsize=(4.1 * len(FILES), 3.4),
                             layout="constrained", sharex=True)
    for ax, lang in zip(np.atleast_1d(axes), FILES):
        s = summary[summary["language"] == lang].sort_values("recall_hateful")
        y = np.arange(len(s))
        ax.barh(y + 0.19, s["recall_hateful"], height=0.36, color=fs.CONTROL,
                label="recall on hateful cases")
        ax.barh(y - 0.19, s["fpr_naming_the_group"], height=0.36, color=fs.HATE,
                label="flagged when the sentence only names the group")
        ax.set_yticks(y)
        ax.set_yticklabels(s["identity"], fontproperties=fp)
        ax.set_xlim(0, 1)
        ax.set_title(f"{lang} — threshold {s['threshold'].iat[0]:.2f}")
        ax.grid(axis="x")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    fs.save(fig, args.out,
            title="Stage 3, identity by identity: what it catches and what it flags on the name "
                  "alone",
            note="Blue: the share of HateCheck's hateful cases against that identity the model "
                 "catches. Vermillion: the share of neutral or positive sentences that merely "
                 "name the identity which it flags anyway. The two together say more than "
                 "either: a model can be both the most sensitive and the most suggestible on "
                 "the same group. HateCheck never entered stage-3 training, so it can judge "
                 "here; these are templates, and the thresholds differ by language, so compare "
                 "identities inside a language and never across languages.")
    print(f"-> {args.out_csv}, {args.out}")


if __name__ == "__main__":
    main()

"""Measure how the Spanish target model ranks posts of three corpora collected around one group each (AUC).
Usage: python stage2_targets/benchmarks/spanish_weak_labels.py   (results/stage2_targets/benchmarks/spanish_weak_labels.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from hatexplain_targets import load_lexicon  # noqa: E402
from target_model import GROUPS, predict  # noqa: E402

# The group each corpus was collected around.
TOPIC = {"hascosva": "immigrants", "misocorpus": "women", "homomex": "gay people"}


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Compute the ROC AUC as the Mann-Whitney statistic on average ranks.

    :param score: [np.ndarray] Scores.
    :param positive: [np.ndarray] True for the positive posts.
    :return: [float] AUC, NaN when a class is empty.
    """
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--superset", default="resources/spanish_hate/es_hf_102024.csv")
    ap.add_argument("--lexicon", default="stage2_targets/lexicon/lexicon_es.csv")
    ap.add_argument("--model-dir", default="results/models/xlmr_target_es")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default="results/stage2_targets/benchmarks/spanish_weak_labels.csv")
    args = ap.parse_args()

    d = pd.read_csv(args.superset)
    d = d[d["dataset"].isin(TOPIC)].copy()
    d["topic"] = d["dataset"].map(TOPIC)
    print(d["dataset"].value_counts().to_string())

    probs = predict(d["text"].astype(str).tolist(), args.model_dir, args.batch_size)

    # Share of the posts of each corpus that name its group, from the lexicon: stage 2 looks for mentions.
    lex = pd.read_csv(args.lexicon)
    lex = lex[(lex["lang"] == "es") & lex["polysemy_note"].isna()]
    pats = load_lexicon(Path(args.lexicon), "es", drop_flagged=True)

    rows = []
    for group in sorted(set(TOPIC.values())):
        col = probs[:, GROUPS.index(group)]
        pos = (d["topic"] == group).to_numpy()
        own = d.loc[pos, "text"].astype(str)
        rows.append({"group": group, "posts_from_its_corpus": int(pos.sum()),
                     "posts_from_the_other_two": int((~pos).sum()),
                     "auc_vs_other_corpora": auc(col, pos),
                     "share_flagged_in_its_corpus": float((col[pos] >= 0.5).mean()),
                     "share_flagged_elsewhere": float((col[~pos] >= 0.5).mean()),
                     "lexicon_terms": int((lex["group"] == group).sum()),
                     "share_naming_the_group": float(own.str.contains(pats[group]).mean())
                     if group in pats else float("nan")})
    t = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    print("\n" + t.round(3).to_string(index=False) + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

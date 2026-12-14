"""Count the posts of each language per operation and side, and whether the pipeline reads that language.
Usage: python stage2_targets/method/corpus_languages.py   (results/stage2_targets/corpus_languages.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--posts", default="datasets/{corpus}_full_posts.csv")
    ap.add_argument("--hate-csv", default="results/stage3_hate/{corpus}_full.csv",
                    help="Stage-3 file of each operation: a language is read when it has posts there.")
    ap.add_argument("--out", default="results/stage2_targets/corpus_languages.csv")
    args = ap.parse_args()

    rows = []
    for corpus in args.corpora:
        d = pd.read_csv(args.posts.format(corpus=corpus), usecols=["language", "isControl"], dtype={"isControl": bool})
        d["language"] = d["language"].fillna("und")
        control = d["isControl"]
        read = set(pd.read_csv(args.hate_csv.format(corpus=corpus), usecols=["language"])["language"].dropna())
        for side, part in (("all", d), ("coordinated", d[~control]), ("control", d[control])):
            n = part["language"].value_counts()
            for lang, k in n.items():
                rows.append({"corpus": corpus, "side": side, "language": lang, "posts": int(k),
                             "share": k / len(part), "read": lang in read})
        cov = d["language"].isin(read).mean()
        top = d["language"].value_counts(normalize=True).head(3)
        print(f"{corpus}: read {cov:.1%} ({', '.join(sorted(read))}); "
              + ", ".join(f"{k} {v:.1%}" for k, v in top.items()))

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

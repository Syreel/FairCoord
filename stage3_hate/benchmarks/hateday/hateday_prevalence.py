"""Compute the share of hate on HateDay's random sample per language, and the share directed at the six groups.
Usage: python stage3_hate/benchmarks/hateday/hateday_prevalence.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from target_model import HATEDAY_MAP as MAP, hateday_groups  # noqa: E402

LANGS = ("en", "es", "ar", "fr")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hateday", default="resources/hateday/hateday.parquet")
    ap.add_argument("--out", default="results/stage3_hate/benchmarks/hateday_prevalence.csv")
    args = ap.parse_args()

    hd = pd.read_parquet(args.hateday)
    rand = hd[hd["weighted"] == 0].copy()
    rand["hate"] = rand["class_clean"] == 2          # 0 normal, 1 offensive, 2 hate
    target = rand["target_majority"].fillna("").astype(str).str.lower()
    hits = hateday_groups(target)
    for g in MAP:
        rand[g] = rand["hate"] & hits[g]
    rand["our_groups"] = rand[list(MAP)].any(axis=1)

    rows = []
    for key, s in rand.groupby("lang_country_hateday"):
        rows.append({"set": key, "tweets": len(s), "hate_posts": int(s["hate"].sum()),
                     "hate_pct": s["hate"].mean() * 100,
                     "hate_on_our_groups_posts": int(s["our_groups"].sum()),
                     "hate_on_our_groups_pct": s["our_groups"].mean() * 100,
                     **{f"{g}_posts": int(s[g].sum()) for g in MAP}})
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"random half: {len(rand):,} tweets over {rand['lang_country_hateday'].nunique()} sets")
    print(f"mean hate prevalence over the sets: {out['hate_pct'].mean():.2f}% (the paper reports 0.7%)\n")
    print(out[out["set"].isin(LANGS)][["set", "tweets", "hate_pct", "hate_on_our_groups_posts",
                                       "hate_on_our_groups_pct"]].round(3).to_string(index=False))
    matched = rand.loc[rand["our_groups"], "target_majority"].str.lower().value_counts().head(20)
    print("\nmost frequent targets mapped onto our groups (check the mapping):\n" + matched.to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

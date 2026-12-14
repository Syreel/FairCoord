"""Count the hateful HateDay posts stage 2 leaves out of the selection whose human target is outside the six groups.
Usage: python stage3_hate/benchmarks/hateday/hateday_unselected_targets.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from target_model import hateday_groups  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hateday", default="resources/hateday/hateday.parquet")
    ap.add_argument("--selection", default="results/stage3_hate/cross_validation/hateday_oof_target_selection.csv",
                    help="Stage-2 selection of the held-out HateDay tweets, from calibrated_count_on_selected.py.")
    ap.add_argument("--out", default="results/stage3_hate/benchmarks/hateday_unselected_targets.csv")
    args = ap.parse_args()

    hd = pd.read_parquet(args.hateday, columns=["tweet_id", "weighted", "lang_country_hateday", "target_majority"])
    hd = hd[hd["weighted"] == 0].astype({"tweet_id": str})
    sel = pd.read_csv(args.selection, usecols=["tweet_id", "lang_country_hateday", "class_clean", "selected"],
                      dtype={"tweet_id": str})
    d = sel[sel["class_clean"] == 2].merge(hd, on=["tweet_id", "lang_country_hateday"], how="left")
    target = d["target_majority"].fillna("").astype(str).str.lower()
    # A post counts as directed at our groups if its annotated target matches any of the six.
    d["our_groups"] = hateday_groups(target).any(axis=1)

    rows = []
    for lang, s in d.groupby("lang_country_hateday"):
        left_out = s[~s["selected"]]
        rows.append({"language": lang, "hateful": len(s), "selected": int(s["selected"].sum()),
                     "left_out": len(left_out), "left_out_on_our_groups": int(left_out["our_groups"].sum()),
                     "left_out_outside_pct": (~left_out["our_groups"]).mean() * 100,
                     "on_our_groups": int(s["our_groups"].sum()),
                     "on_our_groups_selected_pct": s.loc[s["our_groups"], "selected"].mean() * 100})
    r = pd.DataFrame(rows)
    r.to_csv(args.out, index=False)
    print(r.round(1).to_string(index=False))
    left_out = d[~d["selected"]]
    print("\nmost frequent targets of the hate left out, outside the six groups:\n"
          + left_out.loc[~left_out["our_groups"], "target_majority"].str.lower().value_counts().head(15).to_string()
          + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

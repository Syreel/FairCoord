"""Score the lexicon against HateXplain's human targets: per-group recall, precision and F1 over the whole dataset.
Usage: python stage2_targets/discarded/lexicon_and_llm/lexicon_vs_hatexplain.py --dataset <path>/dataset.json --lexicon <csv>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "method"))
from hatexplain_targets import TARGET_MAP, load_lexicon, majority_targets  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="HateXplain Data/dataset.json")
    ap.add_argument("--lexicon", default="stage2_targets/lexicon/lexicon_v1.csv")
    ap.add_argument("--min-agree", type=int, default=2,
                    help="Annotators who must name the target (of 3). Default 2 = majority.")
    ap.add_argument("--out", default="results/stage2_targets/discarded/lexicon_vs_hatexplain_targets.csv")
    ap.add_argument("--drop-flagged", action="store_true",
                    help="Drop the terms flagged as polysemous, to isolate their effect.")
    args = ap.parse_args()

    data = json.load(open(args.dataset))
    pats = load_lexicon(Path(args.lexicon), drop_flagged=args.drop_flagged)
    print(f"=== lexicon: {len(pats)} groups | HateXplain: {len(data):,} posts ===")
    if args.drop_flagged:
        print("    (polysemous terms excluded)")

    rows = []
    for rec in data.values():
        text = " ".join(rec["post_tokens"])
        human = {TARGET_MAP[t] for t in majority_targets(rec, args.min_agree) if t in TARGET_MAP}
        found = {g for g, p in pats.items() if p.search(text)}
        rows.append({"text": text, "human": human, "lex": found})
    df = pd.DataFrame(rows)
    print(f"posts with at least one human target in the taxonomy: "
          f"{df['human'].map(bool).sum():,}")

    out = []
    for g in sorted(TARGET_MAP.values()):
        h = df["human"].map(lambda s: g in s)
        l = df["lex"].map(lambda s: g in s)
        tp, fp, fn = int((h & l).sum()), int((~h & l).sum()), int((h & ~l).sum())
        out.append({"group": g, "human_posts": int(h.sum()), "lexicon_posts": int(l.sum()),
                    "recall": tp / max(tp + fn, 1) * 100,
                    "precision": tp / max(tp + fp, 1) * 100,
                    "F1": 2 * tp / max(2 * tp + fp + fn, 1) * 100})
    res = pd.DataFrame(out).sort_values("F1", ascending=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)

    print("\n=== the lexicon against human judgement, per group (%) ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\nrecall    = of the posts humans call directed at X, how many the lexicon finds")
    print("precision = of the posts where the lexicon finds X, how many humans confirm")

    covered = df["human"].map(bool)
    any_lex = df["lex"].map(bool)
    print(f"\nOverall coverage: of the {covered.sum():,} posts with a human target,")
    print(f"the lexicon names at least one group in {int((covered & any_lex).sum()):,} "
          f"({(covered & any_lex).sum() / max(covered.sum(), 1) * 100:.1f}%).")
    print(f"False alarms: over {int((~covered).sum()):,} posts with NO human target the lexicon "
          f"still fires on {int((~covered & any_lex).sum()):,} "
          f"({(~covered & any_lex).sum() / max((~covered).sum(), 1) * 100:.1f}%).")
    print("\nNOTE: 'no human target' includes non-hostile posts, where")
    print("naming a group is entirely normal. This is not a stage-2 error rate:")
    print("stage 2 does not judge hostility, and these posts are the denominator stage 3 receives.")
    print("\nTrans people are NOT validatable here: HateXplain has no such category.")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
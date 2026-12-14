"""Derive the English identity lexicon from HateXplain's targets: log-odds on train, tuned on val, scored on test.
Usage: python stage2_targets/discarded/lexicon_and_llm/derive_lexicon.py --dataset <path>/dataset.json \\
           --divisions <path>/post_id_divisions.json --out results/stage2_targets/discarded/lexicon_v2.csv
"""
from __future__ import annotations

import argparse
import collections
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
from hatexplain_targets import evaluate_lexicon, load_split_tokens  # noqa: E402

TARGET_MAP = {
    "African": "black people", "Islam": "Muslims", "Women": "women", "Jewish": "jews",
    "Homosexual": "gay people", "Refugee": "immigrants", "Disability": "disabled people",
    "Indigenous": "indigenous people", "Arab": "Arabs", "Asian": "Asians",
    "Hispanic": "Hispanics", "Caucasian": "white people", "Men": "men",
}


def fightin_words(target: list[list[str]], rest: list[list[str]], alpha0: float,
                  min_posts: int) -> pd.DataFrame:
    """Rank the terms of a group by log-odds with an informative Dirichlet prior.

    The background rate that sets each word's prior is the union of the two sets of posts.

    :param target: [list] Token lists of the posts about the group.
    :param rest: [list] Token lists of all other posts.
    :param alpha0: [float] Total pseudo-count of the prior.
    :param min_posts: [int] Distinct posts of the group a term must appear in.
    :return: [pd.DataFrame] One row per term, sorted by z, the standardised log-odds (large z: typical of the group).
    """
    cnt_a = collections.Counter(t for d in target for t in d)
    cnt_b = collections.Counter(t for d in rest for t in d)
    # Dispersion: a term must appear in several distinct posts, so that one author cannot make it.
    docs_a = collections.Counter(t for d in target for t in set(d))
    bg = cnt_a + cnt_b
    n_bg = sum(bg.values())
    n_a, n_b = sum(cnt_a.values()), sum(cnt_b.values())

    rows = []
    for w, d_a in docs_a.items():
        if d_a < min_posts:
            continue
        # The prior pseudo-count is proportional to the word's background frequency, so a
        # common word needs many more occurrences in the group to stand out than a rare one.
        a_w = alpha0 * bg[w] / n_bg
        y_a, y_b = cnt_a[w], cnt_b[w]
        num = (y_a + a_w) / max(n_a + alpha0 - y_a - a_w, 1e-9)
        den = (y_b + a_w) / max(n_b + alpha0 - y_b - a_w, 1e-9)
        delta = math.log(num) - math.log(den)
        sigma = math.sqrt(1 / (y_a + a_w) + 1 / (y_b + a_w))
        rows.append({"term": w, "z": delta / sigma, "posts_target": d_a,
                     "count_target": y_a, "count_rest": y_b})
    return pd.DataFrame(rows).sort_values("z", ascending=False)


def load_citable(path: Path) -> dict[str, dict[str, set[str]]]:
    """Read the English terms of the two published lexica, kept separate by source.

    :param path: [Path] Csv of the lexicon from published sources.
    :return: [dict] Per source, the set of terms of each group; empty when the file is missing.
    """
    if not path.exists():
        return {}
    lex = pd.read_csv(path)
    lex = lex[lex["lang"] == "en"]
    out: dict[str, dict[str, set[str]]] = {}
    for src_key, pattern in [("HateCheck", "HateCheck"), ("HolisticBias", "HolisticBias")]:
        sub = lex[lex["source"].astype(str).str.contains(pattern)]
        out[src_key] = {g: set(str(t).lower() for t in d["term"])
                        for g, d in sub.groupby("group")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--divisions", required=True)
    ap.add_argument("--out", default="results/stage2_targets/discarded/lexicon_v2.csv")
    ap.add_argument("--alpha0", type=float, default=1000.0)
    ap.add_argument("--top-k", type=int, default=40, help="Terms per group.")
    ap.add_argument("--min-z", type=float, default=3.0)
    ap.add_argument("--min-posts", type=int, default=5,
                    help="Distinct posts a term must appear in (dispersion).")
    ap.add_argument("--min-group-posts", type=int, default=100)
    ap.add_argument("--citable", default="stage2_targets/lexicon/lexicon_v1.csv",
                    help="Lexicon from published sources (HateCheck, HolisticBias), for enrichment.")
    args = ap.parse_args()

    tr = load_split_tokens(args.dataset, args.divisions, "train", 2, TARGET_MAP)
    va = load_split_tokens(args.dataset, args.divisions, "val", 2, TARGET_MAP)
    te = load_split_tokens(args.dataset, args.divisions, "test", 2, TARGET_MAP)
    print(f"=== train {len(tr):,} | val {len(va):,} | test {len(te):,} posts ===")

    all_groups = sorted({g for s in tr["groups"] for g in s})
    ranked = {}
    for g in all_groups:
        mask = tr["groups"].map(lambda s: g in s)
        if mask.sum() < args.min_group_posts:
            print(f"  {g}: only {int(mask.sum())} posts in train, skipped")
            continue
        ranked[g] = fightin_words(tr.loc[mask, "tokens"].tolist(),
                                  tr.loc[~mask, "tokens"].tolist(),
                                  args.alpha0, args.min_posts)

    def build(top_k: int, min_z: float, max_groups: int) -> dict[str, set[str]]:
        """Keep the top terms of each group above min_z that are top terms of at most max_groups groups."""
        cand = {g: fw[fw["z"] >= min_z].head(top_k) for g, fw in ranked.items()}
        # A term ranked top for several groups is cross-group vocabulary, not an identity marker.
        spread = collections.Counter(t for d in cand.values() for t in d["term"])
        return {g: {t for t in d["term"] if spread[t] <= max_groups} for g, d in cand.items()}

    # The three knobs are tuned on val by mean F1; test is not looked at until the very end.
    print("\n=== tuning on VAL (test is not looked at) ===")
    grid = []
    for top_k in (10, 15, 20, 30, 40):
        for min_z in (3.0, 5.0, 8.0):
            for max_groups in (1, 2, 3):
                f1 = evaluate_lexicon(va, build(top_k, min_z, max_groups))["F1"].mean()
                grid.append({"top_k": top_k, "min_z": min_z, "max_groups": max_groups,
                             "mean F1 val": f1})
    gd = pd.DataFrame(grid).sort_values("mean F1 val", ascending=False)
    print(gd.head(8).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    best = gd.iloc[0]
    print(f"\nchosen: top_k={int(best.top_k)}, min_z={best.min_z}, "
          f"max_groups={int(best.max_groups)}")

    base = build(int(best.top_k), float(best.min_z), int(best.max_groups))

    # Enrichment decided on val for all groups at once: per group, val is too small.
    cit = load_citable(Path(args.citable))
    if cit:
        print("\n=== enrichment from citable lexica, decided on VAL ===")
        variants = {"derived only (HateXplain)": base}
        for name, extra in [("+ HateCheck", ["HateCheck"]),
                            ("+ HolisticBias", ["HolisticBias"]),
                            ("+ both", ["HateCheck", "HolisticBias"])]:
            merged = {g: set(t) for g, t in base.items()}
            for src in extra:
                for g, terms in cit.get(src, {}).items():
                    if g in merged:
                        merged[g] |= terms
            variants[name] = merged
        vr = pd.DataFrame([{"variant": n, "terms": sum(len(t) for t in v.values()),
                            "mean F1 val": evaluate_lexicon(va, v)["F1"].mean()}
                           for n, v in variants.items()])
        print(vr.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        chosen = vr.sort_values("mean F1 val", ascending=False).iloc[0]["variant"]
        print(f"\nchosen: {chosen}")
        lex = variants[chosen]
    else:
        lex = base

    # Provenance per term: no term without a citation.
    origin: dict[tuple[str, str], list[str]] = {}
    for g, terms in lex.items():
        for t in terms:
            srcs = []
            if t in base.get(g, set()):
                srcs.append("HateXplain-train-fightinwords")
            for src in ("HateCheck", "HolisticBias"):
                if t in cit.get(src, {}).get(g, set()):
                    srcs.append("HateCheck-en" if src == "HateCheck" else "HolisticBias-v1.1")
            origin[(g, t)] = srcs or ["?"]

    records = []
    for g, terms in lex.items():
        fw = ranked[g].set_index("term")
        for t in sorted(terms):
            records.append({"term": t, "lang": "en", "group": g,
                            "z": float(fw.loc[t, "z"]) if t in fw.index else None,
                            "posts_target": int(fw.loc[t, "posts_target"]) if t in fw.index else 0,
                            "source": "+".join(origin[(g, t)])})
        print(f"  {g:20s} -> {len(terms):3d} terms")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out, index=False)

    print("\n=== the derived terms, per group (ordered by z) ===")
    for g, terms in lex.items():
        top = [r["term"] for r in records if r["group"] == g][:22]
        print(f"\n  {g}\n    {', '.join(top)}")

    print("\n" + "=" * 78)
    print("=== VALIDATION ON TEST, never seen by the derivation ===")
    res = evaluate_lexicon(te, lex)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    # The compiled lexicon it replaced, scored on the same split with the same function.
    print("\n=== for comparison, lexicon v1 (HolisticBias + HateCheck) on the same test split ===")
    print("  black 67.7 | gay 67.2 | Muslims 64.7 | immigrants 57.7 | women 42.7 | jews 7.1  (F1)")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
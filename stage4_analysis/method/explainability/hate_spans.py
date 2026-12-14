"""Attribute every hate post of a corpus to its words with Shapley values (attribute), then build the word lists (aggregate).
Usage: see stage4_analysis/method/run_hate_spans.sh
"""
from __future__ import annotations

import argparse
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from common import EXCLUDED, drop_low_coverage, test_rng  # noqa: E402
from span_attribution import HateScorer, Progress, faithfulness, shapley  # noqa: E402

META = ["id", "user", "community", "language", "isControl", "groups", "is_hate", "p_hate"]
# Stripped from both ends of a word before counting it; '#' is kept, hashtags are campaign vocabulary.
PUNCT = "".join(ch for ch in string.punctuation if ch != "#") + "“”‘’«»…¿¡،؛؟"
# Mean Shapley value a word needs to be listed, calibrated on HateXplain val where agreement with
# the annotators' rationales peaks. The raw per-post values stay in span_raw/.
MIN_WEIGHT = 0.03


def as_bool(s: pd.Series) -> pd.Series:
    """Read a column as bool, true only for true values: is_hate is NaN on unselected posts, and astype(bool) reads
    NaN as True.

    :param s: [pd.Series] Column.
    :return: [pd.Series] Bool column.
    """
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))


def load_hate_posts(corpus: str, hate_dir: str, posts_dir: str) -> pd.DataFrame:
    """Read the hate posts (is_hate) of a corpus with their text, in the order of the stage-3 file.

    :param corpus: [str] Corpus, as <op>_full.
    :param hate_dir: [str] Folder of the stage-3 files.
    :param posts_dir: [str] Folder of the posts files.
    :return: [pd.DataFrame] Hate posts with their text.
    """
    st = pd.read_csv(f"{hate_dir}/{corpus}.csv", usecols=META, dtype={"id": str}, low_memory=False)
    st = st[as_bool(st["is_hate"])]
    ids = set(st["id"])
    text = pd.concat(ch[ch["id"].isin(ids)] for ch in
                     pd.read_csv(f"{posts_dir}/{corpus}_posts.csv", usecols=["id", "text"],
                                 dtype={"id": str}, chunksize=200_000))
    df = st.merge(text.drop_duplicates("id"), on="id", how="left")
    df["text"] = df["text"].fillna("").astype(str)
    return df


def attribute(args: argparse.Namespace) -> None:
    """Compute Shapley word attributions for every hate post of one corpus, in resumable chunks.

    Each chunk writes two CSVs under span_raw/<corpus>/ (per-post faithfulness and per-word
    values); a chunk already on disk is skipped, so a rerun continues where it stopped.

    :param args: [argparse.Namespace] Command-line arguments.
    """
    df = load_hate_posts(args.corpus, args.hate_dir, args.posts_dir)
    if args.limit:
        df = df.head(args.limit)
    # Whitespace words, as on HateXplain; words past --max-words mostly never reach the model,
    # which truncates at 128 subword tokens, and would only multiply the cost.
    df["words"] = [t.split()[:args.max_words] for t in df["text"]]
    df = df[df["words"].str.len() > 0].reset_index(drop=True)
    raw = Path(args.out_dir) / "span_raw" / args.corpus
    raw.mkdir(parents=True, exist_ok=True)
    print(f"{args.corpus}: {len(df):,} hate posts, {df['words'].str.len().sum():,} words, "
          f"{args.n_perm} orders -> ~{(df['words'].str.len() + 1).sum() * args.n_perm:,} forwards")

    scorer = HateScorer(args.model_dir, args.batch_size)
    prog = Progress(len(df), args.corpus)
    for ci, s in enumerate(range(0, len(df), args.chunk)):
        done = raw / f"chunk_{ci:04d}_posts.csv"
        if done.exists():
            prog.step(min(args.chunk, len(df) - s), scorer.calls)
            continue
        part = df.iloc[s:s + args.chunk]
        posts = part["words"].tolist()
        # Generators per chunk, so a chunk recomputed after an interruption gives the same values.
        sh, full, empty = shapley(posts, scorer, args.n_perm, test_rng(args.seed, "shapley", ci))
        fa = faithfulness(posts, sh, full, scorer, "eraser")
        rng_random = test_rng(args.seed, "random_words", ci)
        fr = faithfulness(posts, [rng_random.random(len(w)) for w in posts], full, scorer, "eraser")
        pd.DataFrame([{"id": i, "pos": j, "word": w[j], "shapley": float(a[j])}
                      for i, w, a in zip(part["id"], posts, sh) for j in range(len(w))]
                     ).to_csv(raw / f"chunk_{ci:04d}_words.csv", index=False)
        # The posts file is written last: its presence is what marks the chunk as complete.
        pd.DataFrame({"id": part["id"].values, "n_words": [len(w) for w in posts],
                      "p_hate_stage3": part["p_hate"].values, "p_full": full, "p_empty": empty,
                      "efficiency_gap": [abs(a.sum() - (f - e)) for a, f, e in zip(sh, full, empty)],
                      "comprehensiveness": fa["comprehensiveness"], "sufficiency": fa["sufficiency"],
                      "comprehensiveness_random": fr["comprehensiveness"],
                      "sufficiency_random": fr["sufficiency"]}).to_csv(done, index=False)
        prog.step(len(part), scorer.calls)
    print(f"{args.corpus}: attribution complete -> {raw}")


def normalise(word: str) -> str:
    """Normalise a word: lower case, without surrounding punctuation.

    :param word: [str] Word.
    :return: [str] Normalised word, '' for links, mentions and numbers.
    """
    w = word.lower().strip(PUNCT)
    if not w or w.startswith(("http", "www.", "@")) or w.lstrip("#").isdigit() or w == "rt":
        return ""
    return w


def word_table(words: pd.DataFrame, keys: list[str], min_posts: int, min_accounts: int,
               min_weight: float) -> pd.DataFrame:
    """Count, per key and word, posts, accounts, mean Shapley value per occurrence and their sum.

    Ranked on the mean per occurrence, not the sum: a sum rewards frequent words whatever their
    weight, and the minimums keep one account repeating a sentence out.
    `min_weight` is calibrated, not chosen: see MIN_WEIGHT.

    :param words: [pd.DataFrame] One row per word occurrence.
    :param keys: [list] Columns that define a list (side, community, group).
    :param min_posts: [int] Posts a word needs.
    :param min_accounts: [int] Accounts a word needs.
    :param min_weight: [float] Mean Shapley value a word needs.
    :return: [pd.DataFrame] Word lists, ranked within each key.
    """
    t = (words.groupby(keys + ["norm"])
         .agg(n_posts=("id", "nunique"), n_accounts=("user", "nunique"),
              mean_shapley=("shapley", "mean"), sum_shapley=("shapley", "sum"))
         .reset_index())
    t = t[(t["n_posts"] >= min_posts) & (t["n_accounts"] >= min_accounts)
          & (t["mean_shapley"] >= min_weight)]
    return t.sort_values(keys + ["mean_shapley"], ascending=[True] * len(keys) + [False])


def group_terms(word_lang: pd.Series, models_dir: str, batch_size: int = 256) -> pd.DataFrame:
    """Tell whether each word, on its own, names a group: the stage-2 model of its language decides. Separates
    naming a group from attacking it.

    :param word_lang: [pd.Series] Language of each word, indexed by word.
    :param models_dir: [str] Folder of the stage-2 models.
    :param batch_size: [int] Words per forward pass.
    :return: [pd.DataFrame] One row per word and group, with names_group.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage2_targets/method"))
    from target_model import GROUPS, MODEL_BY_LANG, load_thresholds  # noqa: E402

    out = []
    for lang, words in word_lang.groupby(word_lang):
        if lang not in MODEL_BY_LANG:
            continue
        d = Path(models_dir) / MODEL_BY_LANG[lang]
        tuned = load_thresholds(d)
        thr = np.array([tuned[g] for g in GROUPS])
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        terms = words.index.tolist()
        logits = []
        with torch.no_grad():
            for i in range(0, len(terms), batch_size):
                b = tok(terms[i:i + batch_size], truncation=True, max_length=32,
                        padding=True, return_tensors="pt").to(device)
                logits.append(model(**b).logits.float().cpu().numpy())
        probs = 1 / (1 + np.exp(-np.concatenate(logits)))  # multi-label, as in stage 2
        hits = probs >= thr
        out += [{"norm": w, "group": g, "names_group": bool(hits[i, j])}
                for i, w in enumerate(terms) for j, g in enumerate(GROUPS)]
        print(f"    {lang}: {len(terms):,} words scored by {MODEL_BY_LANG[lang]}", flush=True)
        del model
        torch.cuda.empty_cache() if device == "cuda" else None
    return pd.DataFrame(out)


def aggregate(args: argparse.Namespace) -> None:
    """Turn the per-word attributions of every corpus into the word lists and the faithfulness table.

    Words are ranked by mean value per occurrence, filtered by MIN_WEIGHT, with group names
    flagged via stage 2; lists are written per side x group and per community x group.

    :param args: [argparse.Namespace] Command-line arguments.
    """
    out = Path(args.out_dir)
    pooled: dict[str, list[pd.DataFrame]] = {"group": [], "community": []}
    for corpus in args.corpora:
        raw = out / "span_raw" / corpus
        post_files = sorted(raw.glob("chunk_*_posts.csv"))
        if not post_files:
            print(f"{corpus}: no attribution found, skipped")
            continue
        posts = pd.concat(pd.read_csv(f, dtype={"id": str}) for f in post_files)
        words = pd.concat(pd.read_csv(str(f).replace("_posts.csv", "_words.csv"), dtype={"id": str},
                                      keep_default_na=False) for f in post_files)
        meta = pd.read_csv(f"{args.hate_dir}/{corpus}.csv", usecols=META, dtype={"id": str},
                           low_memory=False)
        # Languages read for the corpus, from all its stage-3 rows, not only the hate posts.
        read_langs = tuple(sorted(meta["language"].dropna().unique()))
        meta = meta[meta["id"].isin(set(posts["id"]))]
        posts = posts.merge(meta[["id", "language"]], on="id", how="left")

        # Faithfulness per language: the check HateXplain cannot give outside English.
        fa = (posts.groupby("language")
              .agg(n_posts=("id", "size"), comprehensiveness=("comprehensiveness", "mean"),
                   sufficiency=("sufficiency", "mean"),
                   comprehensiveness_random=("comprehensiveness_random", "mean"),
                   sufficiency_random=("sufficiency_random", "mean"),
                   max_efficiency_gap=("efficiency_gap", "max"))
              .reset_index())
        fa["max_abs_p_vs_stage3"] = float((posts["p_full"] - posts["p_hate_stage3"]).abs().max())
        fa.to_csv(out / f"{corpus}_span_faithfulness.csv", index=False)
        print(f"\n{corpus}: {len(posts):,} posts attributed\n{fa.round(3).to_string(index=False)}")

        words["norm"] = words["word"].astype(str).map(normalise)
        words = words[words["norm"] != ""].merge(meta.drop(columns=["p_hate", "is_hate"]), on="id")
        words["side"] = np.where(as_bool(words["isControl"]), "control", "coordinated")
        # A post naming two groups counts toward both, as in every per-group count of stage 4.
        words = words.assign(group=words["groups"].astype(str).str.split("|")).explode("group")
        words = words[~words["group"].isin(EXCLUDED) & (words["group"] != "nan")]

        side = word_table(words, ["side", "group"], args.min_posts, args.min_accounts, args.min_weight)

        coord = words[words["side"] == "coordinated"].dropna(subset=["community"])
        coord = drop_low_coverage(coord, f"{args.posts_dir}/{corpus}_posts.csv", label=corpus,
                                  langs=read_langs)
        # Only community x group cells attacked by at least --min-community-accounts accounts.
        att = coord.groupby(["community", "group"])["user"].nunique()
        keep = att[att >= args.min_community_accounts].index
        coord = coord.set_index(["community", "group"]).loc[lambda x: x.index.isin(keep)].reset_index()
        com = word_table(coord, ["community", "group"], args.min_posts, args.min_accounts,
                         args.min_weight)

        # By group alone, both sides together: this is what compares corpora with each other.
        by_group = word_table(words, ["group"], args.min_posts, args.min_accounts, args.min_weight)

        if not args.no_group_terms:
            # A word's language is the one most of its posts are in; stage 2 has a model per language.
            lang = words.groupby("norm")["language"].agg(lambda s: s.mode().iat[0])
            listed = set(side["norm"]) | set(com["norm"]) | set(by_group["norm"])
            flags = group_terms(lang[lang.index.isin(listed)], args.models_dir)
            side = side.merge(flags, on=["norm", "group"], how="left")
            com = com.merge(flags, on=["norm", "group"], how="left")
            by_group = by_group.merge(flags, on=["norm", "group"], how="left")
        side.to_csv(out / f"{corpus}_span_words.csv", index=False)
        com.to_csv(out / f"{corpus}_span_words_by_community.csv", index=False)
        pooled["group"].append(by_group.assign(corpus=corpus))
        pooled["community"].append(com.assign(corpus=corpus))
        named = int(side["names_group"].sum()) if "names_group" in side else 0
        print(f"{corpus}: {len(side):,} side x group x word rows ({named} name the group), "
              f"{len(com):,} community rows ({len(keep)} community x group cells) "
              f"-> {out}/{corpus}_span_words*.csv")
        for (sd, g), t in side.groupby(["side", "group"]):
            attack = t[~t["names_group"]] if "names_group" in t else t
            print(f"  {sd:11s} {g:13s} " + ", ".join(attack["norm"].head(8)))

    # Two files that hold every corpus, for reading them together: one per group (the summary that
    # compares corpora, both sides pooled) and one per community.
    for level, parts in pooled.items():
        if not parts:
            continue
        name = f"all_corpora_span_words_by_{level}.csv"
        keys = ["corpus", "group"] if level == "group" else ["corpus", "community", "group"]
        t = pd.concat(parts, ignore_index=True)
        t = t[keys + [c for c in t.columns if c not in keys]]
        t.sort_values(keys + ["mean_shapley"], ascending=[True] * len(keys) + [False]) \
            .to_csv(out / name, index=False)
        print(f"{len(t):,} rows over {t['corpus'].nunique()} corpora -> {out}/{name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("attribute", "aggregate"):
        p = sub.add_parser(name)
        p.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
        p.add_argument("--posts-dir", default="datasets")
        p.add_argument("--out-dir", default="results/stage4_analysis/explainability/csv")
    a = sub.choices["attribute"]
    a.add_argument("--corpus", required=True)
    a.add_argument("--model-dir", default="results/models/xlmr_hate_v5cv_fold1")
    a.add_argument("--n-perm", type=int, default=20, help="Random orders per post, as validated.")
    a.add_argument("--max-words", type=int, default=100)
    a.add_argument("--batch-size", type=int, default=128)
    a.add_argument("--chunk", type=int, default=250, help="Posts per checkpoint file.")
    a.add_argument("--limit", type=int, default=None, help="Cap on posts, for a smoke test.")
    a.add_argument("--seed", type=int, default=42)
    g = sub.choices["aggregate"]
    g.add_argument("--corpora", nargs="+", required=True)
    g.add_argument("--min-posts", type=int, default=10)
    g.add_argument("--min-accounts", type=int, default=5)
    g.add_argument("--min-community-accounts", type=int, default=10,
                   help="The project-wide --min-accounts, on the accounts attacking the group.")
    g.add_argument("--min-weight", type=float, default=MIN_WEIGHT,
                   help="Mean Shapley value a word needs to be listed; calibrated, see MIN_WEIGHT.")
    g.add_argument("--models-dir", default="results/models")
    g.add_argument("--no-group-terms", action="store_true",
                   help="Skip the stage-2 pass that flags words naming the group (needs a GPU).")
    args = ap.parse_args()
    attribute(args) if args.cmd == "attribute" else aggregate(args)


if __name__ == "__main__":
    main()

"""Read the target annotations of HateXplain and the target lexicon, and score a lexicon against them."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import pandas as pd

# The target vocabulary of HateXplain onto the eight groups of the taxonomy; `Arab` names an ethnicity and stays
# apart from Muslims.
TARGET_MAP = {
    "African": "black people",
    "Islam": "Muslims",
    "Women": "women",
    "Jewish": "jews",
    "Homosexual": "gay people",
    "Refugee": "immigrants",
    "Disability": "disabled people",
    "Indigenous": "indigenous people",
}
# HateXplain's own preprocessing placeholders, plus tokens that carry no identity content.
DROP = {"<user>", "<number>", "<percent>", "<money>", "<url>", "rt", "amp", "u", "im", "dont"}
# Closed-class words survive the log-odds when a group's posts are wordier; they name nobody.
STOPWORDS = {
    "the", "they", "them", "their", "these", "those", "this", "that", "there", "then",
    "are", "is", "was", "were", "be", "been", "being", "am", "and", "or", "but", "if",
    "you", "your", "yours", "he", "she", "her", "hers", "his", "him", "it", "its", "we",
    "our", "us", "me", "my", "mine", "who", "whom", "what", "which", "when", "where",
    "how", "why", "all", "any", "some", "no", "not", "nor", "so", "than", "too", "very",
    "can", "will", "just", "should", "would", "could", "do", "does", "did", "have", "has",
    "had", "of", "to", "in", "for", "on", "with", "at", "by", "from", "up", "out", "as",
    "like", "get", "got", "go", "going", "know", "think", "want", "say", "said", "see",
    "one", "two", "even", "still", "back", "much", "many", "more", "most", "other", "same",
    "such", "only", "own", "about", "after", "before", "over", "under", "again", "here",
    "now", "day", "time", "year", "make", "made", "take", "come", "look", "way", "thing",
    "things", "people", "person", "guy", "guys", "man", "lot", "really", "actually",
    "though", "because", "yes", "yeah", "oh", "ok", "okay", "please", "thanks", "well",
    "long", "lose", "prolly", "gonna", "wanna", "cant", "didnt", "doesnt", "isnt", "wont",
}
TOKEN = re.compile(r"[a-z']{2,}")


def load_lexicon(path: Path, lang: str = "en", drop_flagged: bool = False) -> dict[str, re.Pattern]:
    """Compile one regular expression per group that matches any of its terms as a whole word.

    :param path: [Path] Lexicon file, one row per term.
    :param lang: [str] Language of the terms to keep.
    :param drop_flagged: [bool] Leave out the terms with a polysemy note.
    :return: [dict] Compiled expression of each group.
    """
    lex = pd.read_csv(path)
    lex = lex[lex["lang"] == lang]
    if drop_flagged:
        lex = lex[lex["polysemy_note"].fillna("") == ""]
    out = {}
    for g, sub in lex.groupby("group"):
        # Longer terms first, so that a multi-word term wins over its prefix.
        terms = sorted(set(str(t).strip().lower() for t in sub["term"] if str(t).strip()),
                       key=len, reverse=True)
        alts = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in terms)
        out[g] = re.compile(rf"\b(?:{alts})\b", re.I)
    return out


def majority_targets(record: dict, min_agree: int) -> set[str]:
    """Return the target categories named by at least min_agree of the three annotators, each counted once.

    :param record: [dict] One post of HateXplain.
    :param min_agree: [int] Annotators that must name a category.
    :return: [set] Categories in the names of HateXplain, to map with TARGET_MAP.
    """
    counts = collections.Counter(
        t for a in record["annotators"] for t in set(a.get("target", [])))
    return {t for t, n in counts.items() if n >= min_agree}


def majority_label(rec: dict) -> str | None:
    """Return the label at least two of the three annotators agree on.

    :param rec: [dict] HateXplain record.
    :return: [str | None] Majority label, None when all three differ.
    """
    lab, n = collections.Counter(a["label"] for a in rec["annotators"]).most_common(1)[0]
    return lab if n >= 2 else None


def groups_of(rec: dict, min_agree: int, target_map: dict[str, str]) -> set[str]:
    """Return the target groups named by enough annotators, mapped onto the taxonomy.

    Each annotator's list is deduplicated first, so one annotator naming a group twice counts once.

    :param rec: [dict] HateXplain record.
    :param min_agree: [int] Annotators who must name the group.
    :param target_map: [dict] HateXplain category -> group.
    :return: [set] Groups; HateXplain categories outside target_map are dropped.
    """
    c = collections.Counter(t for a in rec["annotators"] for t in set(a.get("target", [])))
    return {target_map[t] for t, n in c.items() if n >= min_agree and t in target_map}


def load_split_tokens(dataset: str, divisions: str, split: str, min_agree: int,
                      target_map: dict[str, str] = TARGET_MAP) -> pd.DataFrame:
    """Read one HateXplain split with cleaned tokens, human target groups and majority label.

    Posts without a majority label are skipped. Tokens are lower-cased, stripped of HateXplain's placeholders
    and of stopwords, and kept only if they look like words (TOKEN).

    :param dataset: [str] HateXplain dataset.json.
    :param divisions: [str] HateXplain post_id_divisions.json.
    :param split: [str] train, val or test.
    :param min_agree: [int] Annotators who must name a group.
    :param target_map: [dict] HateXplain category -> group.
    :return: [pd.DataFrame] One row per post: tokens, groups, label.
    """
    data = json.load(open(dataset))
    rows = []
    for pid in json.load(open(divisions))[split]:
        rec = data.get(pid)
        if not rec or majority_label(rec) is None:
            continue
        toks = [t for t in (w.lower() for w in rec["post_tokens"])
                if t not in DROP and t not in STOPWORDS and TOKEN.fullmatch(t)]
        rows.append({"tokens": toks, "groups": groups_of(rec, min_agree, target_map),
                     "label": majority_label(rec)})
    return pd.DataFrame(rows)


def evaluate_lexicon(df: pd.DataFrame, lex: dict[str, set[str]]) -> pd.DataFrame:
    """Score a lexicon against the human targets: a post is about a group when one of its tokens is a term of it.

    :param df: [pd.DataFrame] Posts, as returned by load_split_tokens.
    :param lex: [dict] Set of terms of each group.
    :return: [pd.DataFrame] Recall, precision and F1 (in %) per group, sorted by F1.
    """
    rows = []
    for g, terms in lex.items():
        human = df["groups"].map(lambda s: g in s)
        found = df["tokens"].map(lambda t: bool(terms & set(t)))
        tp = int((human & found).sum())
        fp = int((~human & found).sum())
        fn = int((human & ~found).sum())
        rec = tp / max(tp + fn, 1) * 100
        pre = tp / max(tp + fp, 1) * 100
        rows.append({"group": g, "terms": len(terms), "human_posts": int(human.sum()),
                     "recall": rec, "precision": pre,
                     "F1": 2 * rec * pre / max(rec + pre, 1e-9)})
    return pd.DataFrame(rows).sort_values("F1", ascending=False)

"""Hold what every stage-4 test shares: loading the stage-3 output, the language coverage guard, the generator of
each test, p-values and the Benjamini-Hochberg correction."""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

# Groups whose label source is too thin to carry a rate. `white people` is not a stage-2 label and matches no post.
EXCLUDED = ("disabled people", "indigenous people", "white people")


def read_languages(pipeline_csv: str) -> tuple:
    """Return the languages a corpus was read in, from its stage-3 output.

    :param pipeline_csv: [str] Stage-3 output of the corpus.
    :return: [tuple] Sorted language codes.
    """
    return tuple(sorted(pd.read_csv(pipeline_csv, usecols=["language"])["language"].dropna().unique()))


def community_coverage(timeline_csv: str, langs: tuple) -> pd.Series:
    """Compute the share of each coordinated community's posts in a language the pipeline reads.

    Computed on the corpus file: the stage-3 output holds only readable posts.

    :param timeline_csv: [str] Corpus file with every post.
    :param langs: [tuple] Languages read.
    :return: [pd.Series] Coverage (%) of each community.
    """
    d = pd.read_csv(timeline_csv, usecols=lambda c: c in {"language", "community", "isControl"})
    d = d[~d["isControl"].astype(bool)].dropna(subset=["community"])
    return d.groupby("community")["language"].apply(lambda s: s.isin(langs).mean() * 100)


def drop_low_coverage(d: pd.DataFrame, timeline_csv: str, min_coverage: float = 50.0,
                      label: str = "", langs: tuple | None = None) -> pd.DataFrame:
    """Remove the community label of coordinated communities read under `min_coverage`.

    A community read on a small, language-selected fraction of its posts would be described as
    if seen whole. Their posts are kept, as coordinated posts without a community: they still
    enter the comparisons between the two sides, and leave every analysis by community.

    :param d: [pd.DataFrame] Posts of load.
    :param timeline_csv: [str] Corpus file with every post.
    :param min_coverage: [float] Smallest coverage (%) a community needs.
    :param label: [str] Prefix of the printed line.
    :param langs: [tuple | None] Languages read; None reads them from d.
    :return: [pd.DataFrame] A copy of d without the community of the communities read too little.
    """
    if langs is None:
        # The languages read for this corpus, from its own stage-3 rows: a fixed list would
        # miss French on iran1, or count it as read where stage 2 never scored it.
        langs = tuple(sorted(d["language"].dropna().unique()))
    cov = community_coverage(timeline_csv, langs)
    low = cov[cov < min_coverage]
    if "community" not in d.columns:
        return d
    # Report only the communities that would otherwise have entered this analysis.
    hit = sorted(set(low.index) & set(d["community"].dropna().unique()))
    if hit:
        detail = ", ".join(f"c{int(k)} {cov[k]:.1f}%" for k in hit)
        print(f"    {label}excluded from community analyses, pipeline reads under "
              f"{min_coverage:.0f}% of their posts: {detail}")
    d = d.copy()
    low_coord = ~d["isControl"].astype(bool) & d["community"].isin(low.index)
    d.loc[low_coord, "community"] = np.nan
    return d


def test_rng(seed: int, test: str, *keys: int) -> np.random.Generator:
    """Return a generator of one test alone, derived from the base seed and the name of the test.

    Tests that draw from separate generators keep their values when another test is added, removed or moved.

    :param seed: [int] Base seed of the script.
    :param test: [str] Name of the test.
    :param keys: [int] Further integers that tell apart separate draws of the same test, such as a chunk index.
    :return: [np.random.Generator] The generator of that test.
    """
    return np.random.default_rng([seed, zlib.crc32(test.encode()), *keys])


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Adjust p-values with the Benjamini-Hochberg step-up: walking from the largest p down,
    q_i = min(q of the next larger p, p_i * n / rank).

    :param pvals: [np.ndarray] P-values.
    :return: [np.ndarray] Q-values, in the input order.
    """
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        prev = min(prev, pvals[i] * n / (n - rank + 1))
        adj[i] = prev
    return adj


def two_sided_p(observed: float, null: np.ndarray) -> float:
    """Compute the two-sided p as the share of null draws at least as far from the null mean as the observation.

    Centred on the null mean, because a finite-sample null of shares is not centred on zero.

    :param observed: [float] Observed statistic.
    :param null: [np.ndarray] Statistic under each permutation.
    :return: [float] P-value.
    """
    centred = null - null.mean()
    return float((np.abs(centred) >= abs(observed - null.mean())).mean())


def centred_p(observed: float, null: np.ndarray) -> float:
    """Compute the two-sided permutation p centred on the null mean, with the +1 that keeps it above zero.

    :param observed: [float] Observed statistic.
    :param null: [np.ndarray] Statistic under each permutation.
    :return: [float] P-value.
    """
    return (np.sum(np.abs(null - null.mean()) >= abs(observed - null.mean())) + 1) / (len(null) + 1)


def load(path: str) -> pd.DataFrame:
    """Read a stage-3 output, restricted to the posts stage 2 selected and to the reportable groups.

    `hit` is the calibrated per-language hate decision (`is_hate`).

    :param path: [str] Stage-3 output.
    :return: [pd.DataFrame] Selected posts with their groups and hit.
    """
    d = pd.read_csv(path)
    d["isControl"] = d["isControl"].astype(bool)
    d["groups"] = d["groups"].fillna("").astype(str).replace({"nan": ""})
    d["groups"] = d["groups"].apply(
        lambda s: "|".join(g for g in s.split("|") if g and g not in EXCLUDED))
    d = d[d["groups"].str.len() > 0].copy()
    d["hit"] = (d["is_hate"] == True) if "is_hate" in d else False
    return d


def explode_groups(d: pd.DataFrame) -> pd.DataFrame:
    """Expand the posts to one row per post and group: a post naming two groups is evidence about both.

    :param d: [pd.DataFrame] Posts with their groups.
    :return: [pd.DataFrame] One row per post and group, the group in column g.
    """
    ex = d.assign(g=d["groups"].str.split("|")).explode("g")
    return ex[ex["g"].str.len() > 0]

"""Compute the calibrated-count thresholds for hate and offensive on held-out HateDay scores, and apply them."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Groups whose label source is too thin to support a rate: excluded from reported rates only.
EXCLUDED = ["disabled people", "indigenous people"]


def calibrated_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Return the score cut that flags as many posts as are truly positive.

    :param p: [np.ndarray] Scores.
    :param y: [np.ndarray] Boolean gold labels.
    :return: [float] The (1 - prevalence) quantile of the scores.
    """
    return float(np.quantile(p, 1 - y.mean()))


def calibrate(te: pd.DataFrame, col: str) -> tuple[dict, dict, list]:
    """Compute the per-language hate and offensive thresholds at the calibrated count on held-out HateDay scores.

    :param te: [pd.DataFrame] Held-out HateDay tweets with lang_country_hateday, class_clean, the hate score and p_off.
    :param col: [str] Column of the hate score.
    :return: [tuple] Hate thresholds, offensive thresholds (both per language) and one report row per language.
    """
    thr, thr_off, report = {}, {}, []
    for lang in ("en", "es", "ar", "fr"):
        g = te[te["lang_country_hateday"] == lang]
        y = (g["class_clean"] == 2).values
        p = g[col].values
        # As many flagged as truly hateful, so precision and recall are equal by construction.
        t = calibrated_threshold(p, y)
        f = p >= t
        thr[lang] = round(t, 4)
        # Offensive is calibrated only on what the hate cut left, so the two bands never claim the same post.
        rest = g[~f]
        y_off = (rest["class_clean"] == 1).values
        t_off = calibrated_threshold(rest["p_off"].values, y_off)
        thr_off[lang] = round(t_off, 4)
        report.append({"language": lang, "hate_threshold": round(t, 4), "posts": len(g),
                       "true_hate": int(y.sum()), "flagged_hate": int(f.sum()),
                       "recall": round(float((f & y).sum() / y.sum()), 3),
                       "precision": round(float(y[f].mean()), 3),
                       "offensive_threshold": round(t_off, 4),
                       "true_offensive_left": int(y_off.sum())})
    return thr, thr_off, report


def flag(d: pd.DataFrame, thr: dict, thr_off: dict) -> None:
    """Write is_hate and is_offensive into a stage-3 frame, in place; the cut follows the language of the post.

    :param d: [pd.DataFrame] Posts with language, p_hate and p_offensive.
    :param thr: [dict] Hate threshold of each language.
    :param thr_off: [dict] Offensive threshold of each language.
    """
    cut = d["language"].map(thr)
    cut_off = d["language"].map(thr_off)
    # NaN on posts never scored (not selected by stage 2) or in a language with no threshold: a missing
    # decision, not a False. Never cast these columns with astype(bool), which reads NaN as True.
    d["is_hate"] = (d["p_hate"] >= cut).where(d["p_hate"].notna() & cut.notna())
    d["is_offensive"] = ((d["p_offensive"] >= cut_off)
                         & (d["is_hate"] != True)).where(d["p_offensive"].notna()  # noqa: E712
                                                         & cut_off.notna())

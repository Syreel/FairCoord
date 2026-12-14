"""Hold what the stage-2 target models share: groups, model of each language, thresholds, inference and F1."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from hatexplain_targets import TARGET_MAP

GROUPS = sorted(TARGET_MAP.values())
# Groups with too few positives to select an epoch or to be reported are left out.
REPORTABLE = [g for g in GROUPS if g not in ("disabled people", "indigenous people")]
# Target model of each post language, under results/models.
MODEL_BY_LANG = {"en": "xlmr_target", "es": "xlmr_target_es", "ar": "xlmr_target_ar", "fr": "xlmr_target_fr"}
# The `group` labels of MLMA onto the taxonomy; `arabs` names an ethnicity and stays apart from Muslims.
MLMA_MAP = {"african_descent": "black people", "immigrants": "immigrants", "refugees": "immigrants",
            "muslims": "Muslims", "jews": "jews", "women": "women", "gay": "gay people",
            "special_needs": "disabled people"}
# Target columns of Measuring Hate Speech onto the taxonomy.
MHS_MAP = {
    "Muslims":           ["target_religion_muslim"],
    "jews":              ["target_religion_jewish"],
    "black people":      ["target_race_black"],
    "women":             ["target_gender_women"],
    "gay people":        ["target_sexuality_gay", "target_sexuality_lesbian"],
    "immigrants":        ["target_origin_immigrant", "target_origin_migrant_worker",
                          "target_origin_undocumented"],
    "indigenous people": ["target_race_native_american"],
    "disabled people":   ["target_disability"],
}
# HateDay's free-text target of hateful posts onto the six reported groups (lgbtq into gay people, feminists into
# women).
HATEDAY_MAP = {
    "Muslims": r"\bmuslim|\bislam",
    "jews": r"\bjew|\bjudí|\bjudi|\bjuif|zionis|sionis|yahud",
    "immigrants": r"immigra|\bmigrant|refugee|\basylum|inmigra|migran|réfugi",
    "women": r"\bwom[ae]n\b|\bgirls?\b|feminis|mujer|femme",
    "gay people": r"\bgay|homosex|lgbt|lesbian|\bqueer",
    "black people": r"\bblack|african|\bnegr|\bnoir",
}
# Identities of Multilingual HateCheck outside the names of the taxonomy.
MHC_ALIAS = {"refugees": "immigrants"}


def prob_column(group: str) -> str:
    """Name the column that holds the probability of a group in the stage-2 files.

    :param group: [str] Group of the taxonomy.
    :return: [str] Column name, p_ followed by the group with underscores for spaces.
    """
    return f"p_{group.replace(' ', '_')}"


def mhs_comments(path: str, means: dict[str, str] | None = None) -> pd.DataFrame:
    """Read Measuring Hate Speech as one row per comment: its text, the share of its annotators that name each group
    (MHS_MAP) and the mean of other annotation columns.

    :param path: [str] Parquet file of Measuring Hate Speech, one row per annotation.
    :param means: [dict | None] Output column -> annotation column to average, such as {"hs": "hatespeech"}.
    :return: [pd.DataFrame] One row per comment, in comment_id order: text, the means, then one column per group.
    """
    means = means or {}
    annotations = list(dict.fromkeys(c for v in MHS_MAP.values() for c in v))
    m = pd.read_parquet(path, columns=["comment_id", "text", *dict.fromkeys(means.values()), *annotations])
    agg = {"text": ("text", "first"), **{k: (v, "mean") for k, v in means.items()}}
    for g, cols in MHS_MAP.items():
        m[f"_{g}"] = m[cols].fillna(False).astype(bool).any(axis=1)
        agg[g] = (f"_{g}", "mean")
    return m.groupby("comment_id").agg(**agg)


def hateday_groups(target: pd.Series) -> pd.DataFrame:
    """Tell which reported groups HateDay's free-text targets name (HATEDAY_MAP).

    :param target: [pd.Series] Free-text target of each post, lower case.
    :return: [pd.DataFrame] One boolean column per group, same index as target.
    """
    return pd.DataFrame({g: target.str.contains(rx, regex=True) for g, rx in HATEDAY_MAP.items()})


def mhc_terms(path: str) -> dict[str, set[str]]:
    """Recover the identity terms of each group from the cases of Multilingual HateCheck.

    :param path: [str] Csv of one language of Multilingual HateCheck.
    :return: [dict] Set of lower-case terms per group, the text each template's [IDENT_*] placeholder became.
    """
    d = pd.read_csv(path).dropna(subset=["case_templ", "test_case", "target_ident"])
    terms: dict[str, set[str]] = {}
    for templ, case, ident in zip(d["case_templ"], d["test_case"], d["target_ident"]):
        parts = re.split(r"\[IDENT_[A-Z]\]", templ)
        if len(parts) != 2:
            continue
        m = re.fullmatch(re.escape(parts[0]) + r"(.+?)" + re.escape(parts[1]), case)
        g = MHC_ALIAS.get(ident.strip().lower(), ident.strip().lower())
        if m and g in {x.lower() for x in GROUPS}:
            terms.setdefault(g, set()).add(m.group(1).strip().lower())
    return terms


def load_thresholds(model_dir: str | Path) -> dict[str, float]:
    """Read the per-group decision thresholds saved with a target model.

    :param model_dir: [str | Path] Folder of the model.
    :return: [dict] Threshold of each group.
    """
    with open(Path(model_dir) / "thresholds.json") as f:
        return json.load(f)


def load_model(model_dir: str | Path) -> tuple:
    """Load a sequence classifier and its tokenizer on the GPU when there is one, in evaluation mode.

    :param model_dir: [str | Path] Model folder or hub name.
    :return: [tuple] Tokenizer, model and device name.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return (AutoTokenizer.from_pretrained(model_dir),
            AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval(), dev)


def predict_loaded(texts: list[str], tok, model, dev: str, batch: int, output: str = "sigmoid") -> np.ndarray:
    """Score texts with a loaded sequence classifier, in batches of texts truncated to 128 tokens.

    :param texts: [list] Texts to score.
    :param tok: [PreTrainedTokenizer] Tokenizer of the model.
    :param model: [torch.nn.Module] Classifier on its device, in evaluation mode.
    :param dev: [str] Device of the model.
    :param batch: [int] Texts per batch.
    :param output: [str] sigmoid (one probability per label), softmax (one distribution per text) or logits.
    :return: [np.ndarray] One row per text, one column per label.
    """
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
            z = model(**b).logits.float()
            if output == "sigmoid":
                z = torch.sigmoid(z)
            elif output == "softmax":
                z = z.softmax(-1)
            out.append(z.cpu().numpy())
    return np.concatenate(out)


def predict(texts: list[str], model_dir: str | Path, batch: int, output: str = "sigmoid") -> np.ndarray:
    """Load a sequence classifier, score texts in batches of texts truncated to 128 tokens, then free it.

    :param texts: [list] Texts to score.
    :param model_dir: [str | Path] Model folder or hub name.
    :param batch: [int] Texts per batch.
    :param output: [str] sigmoid (one probability per label), softmax (one distribution per text) or logits.
    :return: [np.ndarray] One row per text, one column per label.
    """
    import torch

    tok, model, dev = load_model(model_dir)
    p = predict_loaded(texts, tok, model, dev, batch, output)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return p


def f1(y: np.ndarray, p: np.ndarray) -> float:
    """Compute the binary F1 of boolean predictions against boolean truth.

    :param y: [np.ndarray] Truth.
    :param p: [np.ndarray] Predictions.
    :return: [float] F1, 0 when both are empty.
    """
    tp = int((y & p).sum())
    prec = tp / max(int(p.sum()), 1)
    rec = tp / max(int(y.sum()), 1)
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0

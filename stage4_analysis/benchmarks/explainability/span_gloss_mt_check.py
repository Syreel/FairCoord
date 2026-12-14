"""Cross-check the author's glosses of Arabic, Spanish and French words against NLLB-200 translations (GPU).
Usage: python stage4_analysis/benchmarks/explainability/span_gloss_mt_check.py [--input ... --name ...]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import torch
from nltk.corpus import stopwords
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

STOP = set(stopwords.words("english"))
# NLLB language codes of the languages the pipeline reads, besides English.
NLLB = {"ar": "arb_Arab", "es": "spa_Latn", "fr": "fra_Latn"}


def clean(text: str) -> str:
    """Remove links and (anonymised) mentions, which the model would try to translate.

    :param text: [str] Post text.
    :return: [str] Cleaned text.
    """
    text = re.sub(r"https?://\S+|@\S+", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def as_words(token: str) -> str:
    """Rewrite a hashtag or underscore compound as plain words: '#حتى_زوال_إسرائيل' -> 'حتى زوال إسرائيل'.

    :param token: [str] Word.
    :return: [str] Plain words.
    """
    return re.sub(r"[_#]+", " ", token).strip()


def content(text: str) -> set[str]:
    """Extract the lower-cased English content words of a text, stopwords out.

    :param text: [str] English text.
    :return: [set] Content words.
    """
    return {w for w in re.findall(r"[a-z]+", str(text).lower()) if w not in STOP and len(w) > 2}


def gloss_words(gloss: str) -> set[str]:
    """Extract the words a gloss commits to: its explanation in brackets out, CamelCase hashtags split, stopwords
    out unless nothing else is left ('against' is an English stopword).

    :param gloss: [str] Gloss.
    :return: [set] Words.
    """
    g = re.sub(r"\(.*?\)", " ", str(gloss))
    g = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", g)
    return content(g) or {w for w in re.findall(r"[a-z]+", g.lower()) if len(w) > 2}


def agrees(gloss: str, translation: str) -> bool:
    """Tell whether one word of the gloss is in the translation, matching on the first five letters, or the whole
    word when shorter (so 'Zionist' meets 'Zionists', 'kill' meets 'killing'); the translation keeps its stopwords.

    :param gloss: [str] Gloss.
    :param translation: [str] Machine translation.
    :return: [bool] True if they agree.
    """
    target = re.findall(r"[a-z]+", str(translation).lower())
    return any(t.startswith(w[:5]) or w.startswith(t[:5]) and len(t) >= 4
               for w in gloss_words(gloss) for t in target)


def translate(texts: list[str], tok, model, device: str, batch: int, src: str = "arb_Arab") -> list[str]:
    """Translate texts into English.

    :param texts: [list] Texts.
    :param tok: [PreTrainedTokenizer] NLLB tokenizer.
    :param model: [PreTrainedModel] NLLB model.
    :param device: [str] Device, cuda or cpu.
    :param batch: [int] Texts per batch.
    :param src: [str] NLLB code of the source language.
    :return: [list] Translations.
    """
    out = []
    tok.src_lang = src
    bos = tok.convert_tokens_to_ids("eng_Latn")
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True,
                  max_length=256).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=4, max_new_tokens=256)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def main() -> None:
    """Translate each word alone and inside the real posts of the input csv; a gloss agrees when one of its content
    words appears in the translation. A check, not a source of glosses."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="results/stage4_analysis/benchmarks/span_glosses_check/arabic_glosses_to_check.csv")
    ap.add_argument("--out-dir", default="results/stage4_analysis/benchmarks/span_glosses_check")
    ap.add_argument("--model", default="facebook/nllb-200-3.3B")
    ap.add_argument("--glosses", default="results/stage4_analysis/explainability/csv/span_glosses.csv")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="arabic_glosses", help="output prefix: <name>_mt.csv, <name>_mt_posts.csv")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, src_lang="arb_Arab")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    d = pd.read_csv(args.input)
    # The gloss is read now from span_glosses.csv, not from when the posts were extracted.
    g = pd.read_csv(args.glosses)
    d["current_gloss"] = d["word"].map(dict(zip(g["word"], g["gloss"]))).fillna("")
    if "language" not in d.columns:   # an input without the column is Arabic
        d["language"] = "ar"
    words = d.drop_duplicates("word")[["word", "current_gloss", "language"]].reset_index(drop=True)
    posts = d.drop_duplicates("tweet_id")[["tweet_id", "text", "language"]].copy()
    posts["text_clean"] = posts["text"].map(clean)
    words["word_mt"], posts["post_mt"] = "", ""
    for lang, src in NLLB.items():   # one source language per batch
        w, p = words["language"] == lang, posts["language"] == lang
        if w.any():
            words.loc[w, "word_mt"] = translate([as_words(x) for x in words.loc[w, "word"]], tok, model,
                                                device, args.batch, src)
        if p.any():
            posts.loc[p, "post_mt"] = translate(posts.loc[p, "text_clean"].tolist(), tok, model, device,
                                                args.batch, src)

    rows = d.merge(posts[["tweet_id", "text_clean", "post_mt"]], on="tweet_id")
    rows = rows.merge(words[["word", "word_mt"]], on="word")
    rows["gloss_in_post_mt"] = [agrees(g, t) for g, t in zip(rows["current_gloss"], rows["post_mt"])]
    rows.to_csv(Path(args.out_dir) / f"{args.name}_mt_posts.csv", index=False, encoding="utf-8-sig")

    per = (rows.groupby("word", sort=False)
           .agg(current_gloss=("current_gloss", "first"), word_mt=("word_mt", "first"),
                posts=("tweet_id", "nunique"), posts_agreeing=("gloss_in_post_mt", "sum"))
           .reset_index())
    per["posts_agreeing"] = rows.drop_duplicates(["word", "tweet_id"]).groupby("word", sort=False)[
        "gloss_in_post_mt"].sum().reindex(per["word"]).to_numpy()
    per["gloss_in_word_mt"] = [agrees(g, t) for g, t in zip(per["current_gloss"], per["word_mt"])]
    per["verdict"] = [("both" if w and p else "context only" if p else "word only" if w else "neither")
                      for w, p in zip(per["gloss_in_word_mt"], per["posts_agreeing"] > 0)]
    per.to_csv(Path(args.out_dir) / f"{args.name}_mt.csv", index=False, encoding="utf-8-sig")
    print(per.to_string(index=False))
    print(per["verdict"].value_counts().to_string())


if __name__ == "__main__":
    main()

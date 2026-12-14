"""Attribute the stage-3 hate score to the words of a post (occlusion, Shapley, X-MuTeST) and measure faithfulness.
Imported by stage4_analysis/benchmarks/explainability/validate_span_attribution.py and stage4_analysis/method/explainability/hate_spans.py.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage3_hate/method"))

# ERASER's bins: the share of a post's words kept or removed when measuring faithfulness.
BINS = (0.01, 0.05, 0.10, 0.20, 0.50)
# X-MuTeST weights of unigrams, bigrams and trigrams.
NGRAM_WEIGHTS = {1: 0.5, 2: 0.3, 3: 0.2}
# X-MuTeST's evaluation uses the top five tokens as the predicted rationale.
XMUTEST_TOP = 5


class HateScorer:
    """Score p(hatespeech) with the stage-3 model, as stage 3 does (max_length 128, softmax)."""

    def __init__(self, model_dir: str, batch_size: int = 128):
        """Load the model.

        :param model_dir: [str] Model folder or ensemble folder.
        :param batch_size: [int] Texts per forward pass.
        """
        # A model folder or an ensemble folder; for an ensemble p_hate is the members' mean.
        from ensemble_model import load_classifier
        self.tok, self.model = load_classifier(model_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()
        self.hate_idx = {v: k for k, v in self.model.config.id2label.items()}["hatespeech"]
        self.batch_size = batch_size
        self.calls = 0

    def __call__(self, texts: list[str]) -> np.ndarray:
        """Score p(hatespeech) of each text.

        :param texts: [list] Texts.
        :return: [np.ndarray] P(hatespeech) of each text.
        """
        return self.probs(texts)[:, self.hate_idx]

    def probs(self, texts: list[str]) -> np.ndarray:
        """Score the probabilities of all three classes; X-MuTeST's released code averages over them.

        :param texts: [list] Texts.
        :return: [np.ndarray] Probabilities, texts x classes.
        """
        # Sorted by length so each batch pads to its own longest text, not to the longest overall.
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = np.empty((len(texts), self.model.config.num_labels), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i:i + self.batch_size]
                b = self.tok([texts[j] for j in idx], truncation=True, max_length=128,
                             padding=True, return_tensors="pt").to(self.device)
                out[idx] = torch.softmax(self.model(**b).logits, dim=-1).float().cpu().numpy()
        self.calls += len(texts)
        return out


def occlusion(posts: list[list[str]], scorer: HateScorer) -> tuple[list[np.ndarray], np.ndarray]:
    """Attribute to each word p_hate of the whole post minus p_hate of the post without that word.

    One forward per word plus one for the post. All variants of all posts go to the scorer
    together, so batches mix posts and the GPU stays full.

    :param posts: [list] Words of each post.
    :param scorer: [HateScorer] Scorer.
    :return: [tuple] Attribution of each word of each post, and p_hate of each full post.
    """
    texts, owner = [], []
    for i, w in enumerate(posts):
        texts.append(" ".join(w))
        owner.append((i, -1))
        for j in range(len(w)):
            texts.append(" ".join(w[:j] + w[j + 1:]))
            owner.append((i, j))
    p = scorer(texts)
    full = np.zeros(len(posts), dtype=np.float32)
    attr = [np.zeros(len(w), dtype=np.float32) for w in posts]
    for k, (i, j) in enumerate(owner):
        if j < 0:
            full[i] = p[k]
    for k, (i, j) in enumerate(owner):
        if j >= 0:
            attr[i][j] = full[i] - p[k]
    return attr, full


class WordTokenizer:
    """Split on whitespace for shap, so feature j is word j of the post (HateXplain's unit)."""

    def __call__(self, s: str, return_offsets_mapping: bool = False, **_) -> dict:
        """Tokenise a text into its whitespace words.

        :param s: [str] Text.
        :param return_offsets_mapping: [bool] Whether to return the span of each word.
        :return: [dict] input_ids, and offset_mapping if asked.
        """
        spans, pos = [], 0
        for w in s.split():
            start = s.index(w, pos)
            spans.append((start, start + len(w)))
            pos = start + len(w)
        out = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


# What shap writes in place of a removed word; the model wrapper drops it, so the word is deleted.
DELETED = "\x00"


def shapley(posts: list[list[str]], scorer: HateScorer, n_perm: int,
            rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Compute Shapley values of the words with shap.PermutationExplainer.

    Features are whole words, and a removed word is deleted from the text. n_perm orders per post:
    n_perm / 2 antithetic pairs, max_evals = n_perm / 2 * (2 * words + 1). Each post's values sum to
    p(full) - p(empty), which the caller checks. The values depend only on rng: one seed drawn from it
    seeds both shap and numba, whose own generator shuffles the words.

    :param posts: [list] Words of each post.
    :param scorer: [HateScorer] Scorer.
    :param n_perm: [int] Word orders per post.
    :param rng: [np.random.Generator] Generator of this test.
    :return: [tuple] Values of each word of each post, p(full) and p(empty) of each post.
    """
    import shap
    from numba import njit

    @njit
    def seed_numba(seed):
        """Seed numba's own generator."""
        np.random.seed(seed)

    def f(texts):
        """Score the masked texts, dropping the deleted words."""
        return scorer([" ".join(str(t).replace(DELETED, " ").split()) for t in texts])

    pairs = max(1, n_perm // 2)
    masker = shap.maskers.Text(WordTokenizer(), mask_token=DELETED, collapse_mask_token=False)
    # shap's seed does not reach numba's generator, used by its word shuffle inside jitted code.
    seed = int(rng.integers(2**31 - 1))
    seed_numba(seed)
    expl = shap.explainers.Permutation(f, masker, seed=seed)
    attr, empty = [], []
    for w in posts:
        e = expl([" ".join(w)], max_evals=pairs * (2 * len(w) + 1), batch_size=2 * len(w) + 1, silent=True)
        assert e.values.shape[1] == len(w), "shap features are not the post's words"
        attr.append(np.asarray(e.values[0], dtype=np.float64))
        empty.append(float(e.base_values[0]))
    full = scorer([" ".join(w) for w in posts]).astype(np.float64)
    return attr, full, np.array(empty)


def ngram_xmutest(posts: list[list[str]], scorer: HateScorer) -> tuple[list[np.ndarray], np.ndarray]:
    """Compute the X-MuTeST n-gram attribution as published.

    Every unigram, bigram and trigram is scored ON ITS OWN, Delta = |p(post) - p(n-gram)|; a
    word's score is the weighted mean of Delta over the n-grams containing it (weights 0.5, 0.3,
    0.2), normalised to sum to one. The published method takes the model's output for the class; here
    it is p(hatespeech), the score every other method explains. Cost: about 3 forwards per word.

    :param posts: [list] Words of each post.
    :param scorer: [HateScorer] Scorer.
    :return: [tuple] Attribution of each word of each post, and p_hate of each full post.
    """
    texts, owner = [], []
    for i, w in enumerate(posts):
        texts.append(" ".join(w))
        owner.append((i, 0, -1))
        for n in NGRAM_WEIGHTS:
            for s in range(len(w) - n + 1):
                texts.append(" ".join(w[s:s + n]))
                owner.append((i, n, s))
    p = scorer(texts)
    full = np.zeros(len(posts), dtype=np.float32)
    for k, (i, n, s) in enumerate(owner):
        if s < 0:
            full[i] = p[k]
    acc = {(i, n): np.zeros(len(w)) for i, w in enumerate(posts) for n in NGRAM_WEIGHTS}
    cnt = {(i, n): np.zeros(len(w)) for i, w in enumerate(posts) for n in NGRAM_WEIGHTS}
    for k, (i, n, s) in enumerate(owner):
        if s >= 0:
            acc[i, n][s:s + n] += abs(full[i] - p[k])
            cnt[i, n][s:s + n] += 1
    attr = []
    for i, w in enumerate(posts):
        e = sum(wt * acc[i, n] / np.maximum(cnt[i, n], 1) for n, wt in NGRAM_WEIGHTS.items())
        attr.append(e / e.sum() if e.sum() > 0 else e)
    return attr, full


def ngram_xmutest_code(posts: list[list[str]], scorer: HateScorer) -> tuple[list[np.ndarray], np.ndarray]:
    """Compute the X-MuTeST attribution as its released code does: differences averaged over all classes, and the
    LOWEST-scoring words taken as the rationale (returned negated, so higher = more important).
    Unlike that code, scores stay per word position instead of per word string.

    :param posts: [list] Words of each post.
    :param scorer: [HateScorer] Scorer.
    :return: [tuple] Attribution of each word of each post, and p_hate of each full post.
    """
    texts, owner = [], []
    for i, w in enumerate(posts):
        texts.append(" ".join(w))
        owner.append((i, 0, -1))
        for n in NGRAM_WEIGHTS:
            for s in range(len(w) - n + 1):
                texts.append(" ".join(w[s:s + n]))
                owner.append((i, n, s))
    p = scorer.probs(texts)
    orig = {i: p[k] for k, (i, n, s) in enumerate(owner) if s < 0}
    acc = [np.zeros(len(w)) for w in posts]
    cnt = [np.zeros(len(w)) for w in posts]
    for k, (i, n, s) in enumerate(owner):
        if s >= 0:
            acc[i][s:s + n] += NGRAM_WEIGHTS[n] * np.abs(orig[i] - p[k]).mean()
            cnt[i][s:s + n] += 1
    attr = []
    for a, c in zip(acc, cnt):
        e = a / np.maximum(c, 1)
        attr.append(-(e / e.sum()) if e.sum() > 0 else -e)
    return attr, np.array([orig[i][scorer.hate_idx] for i in range(len(posts))])


def top_k(attr: np.ndarray, frac: float) -> np.ndarray:
    """Select the ceil(frac * words) highest-scoring words, at least one.

    :param attr: [np.ndarray] Attribution of each word.
    :param frac: [float] Share of the words.
    :return: [np.ndarray] Indices of the selected words.
    """
    k = min(len(attr), max(1, math.ceil(frac * len(attr))))
    return np.argsort(-attr, kind="stable")[:k]


def faithfulness(posts: list[list[str]], attrs: list[np.ndarray], full: np.ndarray,
                 scorer: HateScorer, protocol: str = "eraser") -> dict[str, np.ndarray]:
    """Measure comprehensiveness and sufficiency per post, under one of two protocols.

    Comprehensiveness = p(full) - p(post without its top words): high means the words were needed.
    Sufficiency = p(full) - p(only its top words): low means they were enough.
    eraser: averaged over BINS (AOPC), words deleted.
    xmutest: the top five words, the others (or those five) replaced by the model's mask token.

    :param posts: [list] Words of each post.
    :param attrs: [list] Attribution of each word of each post.
    :param full: [np.ndarray] P_hate of each full post.
    :param scorer: [HateScorer] Scorer.
    :param protocol: [str] Protocol, eraser or xmutest.
    :return: [dict] Comprehensiveness and sufficiency of each post.
    """
    mask = scorer.tok.mask_token
    texts, owner = [], []
    for i, (w, a) in enumerate(zip(posts, attrs)):
        if protocol == "eraser":
            cuts = [set(top_k(a, frac).tolist()) for frac in BINS]
        else:
            cuts = [set(np.argsort(-a, kind="stable")[:XMUTEST_TOP].tolist())]
        for b, top in enumerate(cuts):
            if protocol == "eraser":
                without = [x for j, x in enumerate(w) if j not in top]
                only = [x for j, x in enumerate(w) if j in top]
            else:
                without = [mask if j in top else x for j, x in enumerate(w)]
                only = [x if j in top else mask for j, x in enumerate(w)]
            texts += [" ".join(without), " ".join(only)]
            owner += [(i, b, 0), (i, b, 1)]
    p = scorer(texts)
    n_cuts = len(BINS) if protocol == "eraser" else 1
    drop = np.zeros((len(posts), n_cuts, 2))
    for k, (i, b, c) in enumerate(owner):
        drop[i, b, c] = full[i] - p[k]
    return {"comprehensiveness": drop[:, :, 0].mean(axis=1), "sufficiency": drop[:, :, 1].mean(axis=1)}


class Progress:
    """Print one line per chunk: posts done, forwards, minutes, rough time left."""

    def __init__(self, total: int, label: str):
        """Start the clock.

        :param total: [int] Posts to process.
        :param label: [str] Text at the start of each line.
        """
        self.total, self.label, self.t0, self.done = total, label, time.time(), 0

    def step(self, n: int, calls: int) -> None:
        """Advance the counter by `n` posts and print elapsed time and an estimate of what is left.

        :param n: [int] Posts just processed.
        :param calls: [int] Forwards so far.
        """
        self.done += n
        m = (time.time() - self.t0) / 60
        left = m / max(self.done, 1) * (self.total - self.done)
        print(f"    {self.label} {self.done:,}/{self.total:,} posts  {calls:,} forwards  "
              f"{m:.1f} min, ~{left:.0f} left", flush=True)

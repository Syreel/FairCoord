"""Load a stage-3 hate model, or an ensemble folder whose thresholds.json lists its members, and score texts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch


def members(model_dir: str) -> list[str]:
    """List the member folders of an ensemble folder.

    :param model_dir: [str] Model folder or ensemble folder.
    :return: [list] Member folders, empty for an ordinary model folder.
    """
    f = Path(model_dir) / "thresholds.json"
    return json.load(open(f)).get("members", []) if f.exists() else []


def hate_thresholds(model_dir: str | Path, key: str = "thresholds") -> dict[str, float]:
    """Read the per-language decision thresholds saved with a hate model or ensemble.

    :param model_dir: [str | Path] Model folder or ensemble folder.
    :param key: [str] Entry of thresholds.json, such as thresholds or offensive_thresholds.
    :return: [dict] Threshold of each language.
    """
    with open(Path(model_dir) / "thresholds.json") as f:
        return json.load(f)[key]


class Ensemble(torch.nn.Module):
    """Average the members' class probabilities, returned as logits equal to the log of the mean.

    A softmax of these logits gives back exactly the mean, so callers treat the ensemble as one classifier.
    """

    def __init__(self, models: list[torch.nn.Module]):
        super().__init__()
        self.members = torch.nn.ModuleList(models)
        self.config = models[0].config

    def forward(self, **inputs):
        from transformers.modeling_outputs import SequenceClassifierOutput
        p = torch.stack([torch.softmax(m(**inputs).logits.float(), dim=-1) for m in self.members]).mean(0)
        return SequenceClassifierOutput(logits=torch.log(p))


def load_classifier(model_dir: str):
    """Load the tokenizer and the classifier of a model folder or an ensemble folder.

    :param model_dir: [str] Model folder or ensemble folder; the members share one tokenizer.
    :return: [tuple] Tokenizer and model (an Ensemble for an ensemble folder).
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    paths = members(model_dir)
    if not paths:
        return (AutoTokenizer.from_pretrained(model_dir),
                AutoModelForSequenceClassification.from_pretrained(model_dir))
    return (AutoTokenizer.from_pretrained(paths[0]),
            Ensemble([AutoModelForSequenceClassification.from_pretrained(p) for p in paths]))


def load_for_inference(model_dir: str):
    """Load a model or ensemble folder on the GPU when there is one, in evaluation mode.

    :param model_dir: [str] Model folder or ensemble folder.
    :return: [tuple] Tokenizer, model and device name.
    """
    tok, model = load_classifier(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tok, model.to(device).eval(), device


def class_index(config, name: str) -> int:
    """Return the output column of a named class.

    :param config: [PretrainedConfig] Configuration of the classifier, with its id2label.
    :param name: [str] Class name, such as hatespeech or offensive.
    :return: [int] Column index.
    """
    return {str(v): k for k, v in config.id2label.items()}[name]


def score(texts: list[str], model, tok, device: str, batch_size: int, label: str = "") -> np.ndarray:
    """Compute the class probabilities of every text, in input order: softmax, or one sigmoid per class for a
    multi-label head.

    :param texts: [list] Texts to score.
    :param model: [torch.nn.Module] Classifier already on the device.
    :param tok: [PreTrainedTokenizer] Its tokenizer.
    :param device: [str] Device of the model.
    :param batch_size: [int] Texts per batch.
    :param label: [str] Tag of the progress lines; no progress lines when empty.
    :return: [np.ndarray] One row per text, one column per class.
    """
    multilabel = model.config.problem_type == "multi_label_classification"
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            b = tok(texts[i:i + batch_size], truncation=True, max_length=128,
                    padding=True, return_tensors="pt").to(device)
            z = model(**b).logits.float()
            out.append((torch.sigmoid(z) if multilabel else torch.softmax(z, dim=-1)).cpu().numpy())
            if label and i and i % (batch_size * 200) == 0:
                done = i / len(texts)
                print(f"    {label} {done * 100:5.1f}%  ({(time.time() - t0) / 60:.1f} min, "
                      f"~{(time.time() - t0) / max(done, 1e-9) * (1 - done) / 60:.0f} left)",
                      flush=True)
    return np.concatenate(out)


def class_probabilities(texts: list[str], model_dir: str, batch_size: int):
    """Score every text with a model folder, an ensemble folder or a hub model, then free the model.

    :param texts: [list] Texts to score.
    :param model_dir: [str] Model folder, ensemble folder or hub name.
    :param batch_size: [int] Texts per batch.
    :return: [tuple] Class probabilities (one row per text) and the model configuration.
    """
    tok, model, device = load_for_inference(model_dir)
    p, config = score(texts, model, tok, device, batch_size), model.config
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return p, config


def hate_scores(texts: list[str], model_dir: str, batch_size: int) -> np.ndarray:
    """Compute p(hatespeech) of a model or ensemble folder for every text.

    :param texts: [list] Texts to score.
    :param model_dir: [str] Model folder or ensemble folder.
    :param batch_size: [int] Texts per batch.
    :return: [np.ndarray] One probability per text.
    """
    p, config = class_probabilities(texts, model_dir, batch_size)
    return p[:, class_index(config, "hatespeech")]

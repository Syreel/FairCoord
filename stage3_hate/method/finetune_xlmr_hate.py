"""Fine-tune XLM-R as the stage-3 three-class hate classifier (normal, offensive, hatespeech) on HateDay and more.
Usage: python stage3_hate/method/finetune_xlmr_hate.py --no-es-superset --epochs 6 --stop-epoch 3 --cv-folds 5 \\
           --cv-fold 0 --heldout-out <scores.parquet> --out-dir <model folder>
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

LABELS = ["normal", "offensive", "hatespeech"]
HATE_IDX = 2
BIN_NEG, BIN_POS = 3, 4          # sentinel labels routed to the binary branch of the loss
# HateDay sets written in each read language: English also has the four country sets.
LANGUAGE_SETS = {"en": ("en", "US", "india", "kenya", "nigeria"), "es": ("es",), "ar": ("ar",), "fr": ("fr",)}


def ar_mlma_class(s: str) -> int | None:
    """Map one ar_mlma sentiment string onto the three classes.

    normal alone -> 0; normal with any other label -> dropped; anything with hateful -> 2;
    abusive, offensive or disrespectful -> 1; anything else -> dropped.

    :param s: [str] Sentiment of an ar_mlma row.
    :return: [int | None] Class, None when the row is dropped.
    """
    s = str(s).strip()
    if "normal" in s:
        return 0 if s == "normal" else None
    if "hateful" in s:
        return 2
    if any(k in s for k in ("abusive", "offensive", "disrespectful")):
        return 1
    return None


def load_sources(args) -> tuple[list, np.ndarray, pd.DataFrame]:
    """Collect the training texts and labels of every enabled source, and the held-out HateDay tweets.

    Labels are 0/1/2 for three-class sources and BIN_NEG/BIN_POS for binary ones (routed to the masked branch of
    the loss). A source whose file is missing is skipped with a warning.

    :param args: [argparse.Namespace] Command-line arguments.
    :return: [tuple] Training texts, their labels and the held-out HateDay tweets.
    """
    texts, ys, prov = [], [], []

    hd = pd.read_parquet(args.hateday)
    rand = hd[hd.weighted == 0].reset_index(drop=True)
    split_seed = getattr(args, "split_seed", None)
    rng = np.random.default_rng(args.seed if split_seed is None else split_seed)
    outer = rand.iloc[0:0]
    # Split the random sample in half by tweet: one half trains, the other stays pristine as
    # the representative benchmark. The weighted sample joins training minus any overlap.
    if getattr(args, "cv_all", False):
        # Final model of the cross-validation: the whole random sample trains, nothing is held out.
        hd_train, hd_test = rand, rand.iloc[0:0]
    elif getattr(args, "cv_folds", 0):
        # k folds, stratified by partition and class so each fold has its share of the rare hate.
        fold = np.empty(len(rand), dtype=int)
        for _, idx in rand.groupby(["lang_country_hateday", "class_clean"]).groups.items():
            idx = rng.permutation(np.asarray(idx))
            fold[idx] = np.arange(len(idx)) % args.cv_folds
        # Identical texts (retweets, copies) share the fold of their first occurrence, so no
        # held-out text is ever seen in training under another tweet id.
        fold = pd.Series(fold, index=rand.index).groupby(rand.text.astype(str)).transform("first").to_numpy()
        if getattr(args, "cv_inner", None) is not None:
            # Hyperparameter search inside the training folds of one member: its held-out fold is
            # left out entirely and another fold validates, so no held-out tweet guides the choice.
            outer = rand[fold == args.cv_fold]
            hd_train = rand[(fold != args.cv_fold) & (fold != args.cv_inner)]
            hd_test = rand[fold == args.cv_inner]
        else:
            hd_train, hd_test = rand[fold != args.cv_fold], rand[fold == args.cv_fold]
    else:
        mask = rng.random(len(rand)) < 0.5
        hd_train, hd_test = rand[mask], rand[~mask]
    excluded = pd.concat([hd_test, outer])
    test_ids = set(excluded.tweet_id)
    wt = hd[(hd.weighted == 1) & (~hd.tweet_id.isin(test_ids))]
    if getattr(args, "cv_folds", 0) and not getattr(args, "cv_all", False):
        wt = wt[~wt.text.astype(str).isin(set(excluded.text.astype(str)))]
    hd_tr = pd.concat([hd_train, wt], ignore_index=True)
    if getattr(args, "language", None):
        # One language only. The folds and the removal of held-out texts are those computed above on
        # the whole sample, so each fold holds out exactly the tweets the ensemble member held out.
        sets = LANGUAGE_SETS[args.language]
        hd_tr = hd_tr[hd_tr.lang_country_hateday.isin(sets)]
        hd_test = hd_test[hd_test.lang_country_hateday.isin(sets)]
    if args.use_hateday:
        # All offensive and hateful tweets are kept; neutral ones are subsampled to
        # neutral_ratio per non-neutral tweet (the true prior, 94.9% neutral in the random sample,
        # does not train).
        keep = hd_tr[hd_tr.class_clean > 0]
        neutral = hd_tr[hd_tr.class_clean == 0]
        n_keep = min(len(neutral), int(args.neutral_ratio * len(keep)))
        neutral = neutral.sample(n_keep, random_state=args.seed)
        sub = pd.concat([keep, neutral], ignore_index=True)
        texts += sub.text.astype(str).tolist()
        ys += sub.class_clean.astype(int).tolist()
        prov += ["hateday"] * len(sub)
        print(f"  hateday      : {len(sub):>7,}  " +
              ", ".join(f"{l}={int((sub.class_clean == i).sum())}" for i, l in enumerate(LABELS)))

    if args.use_hatexplain:
        d = json.load(open(args.hatexplain))
        div = json.load(open(args.divisions))
        n = 0
        for pid in div["train"]:
            c = collections.Counter(a["label"] for a in d[pid]["annotators"])
            lab, cnt = c.most_common(1)[0]
            if cnt < 2 or lab not in LABELS:
                continue
            texts.append(" ".join(d[pid]["post_tokens"]))
            ys.append(LABELS.index(lab))
            prov.append("hatexplain")
            n += 1
        print(f"  hatexplain   : {n:>7,}")

    for flag, path in (("use_es_superset", args.es_superset), ("use_ar_superset", args.ar_superset)):
        # A missing source file is skipped, with a warning.
        if getattr(args, flag) and not Path(path).exists():
            print(f"  WARNING: {path} not found, source skipped")

    if args.use_es_superset and Path(args.es_superset).exists():
        s = pd.read_csv(args.es_superset)
        s = s[s.labels.notna()]
        texts += s.text.astype(str).tolist()
        ys += [BIN_POS if v >= 0.5 else BIN_NEG for v in s.labels]
        prov += ["es_superset"] * len(s)
        print(f"  es_superset  : {len(s):>7,}  (binary, {int((s.labels >= 0.5).sum())} positive)")

    if args.use_ar_superset and Path(args.ar_superset).exists():
        a = pd.read_csv(args.ar_superset)
        col = "labels" if "labels" in a else a.columns[1]
        a = a[a[col].notna()]
        tcol = "text" if "text" in a else a.columns[0]
        texts += a[tcol].astype(str).tolist()
        ys += [BIN_POS if float(v) >= 0.5 else BIN_NEG for v in a[col]]
        prov += ["ar_superset"] * len(a)
        print(f"  ar_superset  : {len(a):>7,}  (binary)")

    if args.use_ar_mlma:
        a = pd.read_csv(args.ar_mlma)
        a["cls"] = [ar_mlma_class(v) for v in a.sentiment]
        a = a[a.cls.notna()]
        texts += a.tweet.astype(str).tolist()
        ys += a.cls.astype(int).tolist()
        prov += ["ar_mlma"] * len(a)
        print(f"  ar_mlma      : {len(a):>7,}  " +
              ", ".join(f"{l}={int((a.cls == i).sum())}" for i, l in enumerate(LABELS)))

    return texts, np.array(ys, dtype=np.int64), hd_test


class MixedDataset(Dataset):
    """Hold tokenised texts with an integer label each (0-2 three-class, 3-4 binary sentinels)."""

    def __init__(self, texts, ys, tok, max_length=128):
        self.enc = tok(list(texts), truncation=True, max_length=max_length, padding=False)
        self.ys = ys

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.ys[i])
        return item


def ap_auc(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Compute the average precision and the ROC AUC (Mann-Whitney statistic on average ranks) of scores.

    :param y: [np.ndarray] 0/1 truth.
    :param p: [np.ndarray] Scores.
    :return: [tuple] Average precision and AUC.
    """
    o = np.argsort(-p)
    ys = y[o]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ap = float((prec * ys).sum() / max(ys.sum(), 1))
    r = pd.Series(p).rank().values
    n1, n0 = y.sum(), (~y.astype(bool)).sum()
    auc = float((r[y.astype(bool)].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
    return ap, auc


def compute_metrics(eval_pred) -> dict:
    """Compute the AP and AUC of p(hatespeech) on the evaluation tweets; ap_hate selects the best epoch.

    :param eval_pred: [EvalPrediction] Logits and labels from the Trainer.
    :return: [dict] The metrics ap_hate and auc_hate.
    """
    logits, y = eval_pred
    e = np.exp(logits - logits.max(-1, keepdims=True))
    p = (e / e.sum(-1, keepdims=True))[:, HATE_IDX]
    ap, auc = ap_auc((y == HATE_IDX).astype(int), p)
    return {"ap_hate": ap, "auc_hate": auc}


def main() -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--hateday", default="resources/hateday/hateday.parquet")
    ap_.add_argument("--hatexplain", default="resources/hatexplain/dataset.json")
    ap_.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap_.add_argument("--es-superset", default="resources/spanish_hate/es_hf_102024.csv")
    ap_.add_argument("--ar-superset", default="resources/arabic_hate/ar_hf_112024.csv")
    ap_.add_argument("--ar-mlma", default="resources/hatexplain/ar_mlma.csv")
    for s in ("hateday", "hatexplain", "es-superset", "ar-superset", "ar-mlma"):
        ap_.add_argument(f"--no-{s}", dest=f"use_{s.replace('-', '_')}",
                         action="store_false", default=True)
    ap_.add_argument("--neutral-ratio", type=float, default=3.0,
                     help="Neutral HateDay posts kept, as a multiple of the non-neutral ones. "
                          "Training on the true 99.6%% neutral prior is not learnable.")
    ap_.add_argument("--model", default="xlm-roberta-large")
    ap_.add_argument("--epochs", type=int, default=3)
    ap_.add_argument("--batch-size", type=int, default=32)
    ap_.add_argument("--lr", type=float, default=1e-5)
    ap_.add_argument("--warmup-ratio", type=float, default=0.1)
    ap_.add_argument("--eval-size", type=int, default=30000)
    ap_.add_argument("--seed", type=int, default=43)
    ap_.add_argument("--out-dir", required=True)
    ap_.add_argument("--cv-folds", type=int, default=0, help="k of a k-fold split of the random sample.")
    ap_.add_argument("--cv-fold", type=int, default=0, help="Which fold is held out.")
    ap_.add_argument("--cv-all", action="store_true", help="Train on the whole random sample.")
    ap_.add_argument("--stop-epoch", type=int, default=0,
                     help="Stop after this epoch of the --epochs schedule, chosen in advance: no "
                          "held-out data selects the epoch, so it can be used for every fold.")
    ap_.add_argument("--heldout-out", default=None,
                     help="Score the held-out tweets with the final model and write them here.")
    ap_.add_argument("--no-save-model", action="store_true")
    ap_.add_argument("--language", choices=sorted(LANGUAGE_SETS), default=None,
                     help="Train on one language only: its HateDay sets, plus HateXplain for English "
                          "and ar_mlma for Arabic.")
    ap_.add_argument("--cv-inner", type=int, default=None,
                     help="Validation fold for a hyperparameter search: --cv-fold is left out entirely, "
                          "and the AP on this fold is reported at every epoch.")
    ap_.add_argument("--split-seed", type=int, default=None,
                     help="Seed of the fold partition, if different from --seed (default: --seed).")
    args = ap_.parse_args()
    if args.language:
        # The other sources are each in one language, so they stay only with their own.
        args.use_hatexplain &= args.language == "en"
        args.use_ar_mlma &= args.language == "ar"
        args.use_ar_superset &= args.language == "ar"
        args.use_es_superset &= args.language == "es"

    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    print("training sources:")
    texts, ys, hd_test = load_sources(args)
    print(f"  TOTAL        : {len(texts):>7,}")

    # Epochs are compared on a fixed random subsample of the held-out half (eval_size tweets),
    # to keep each evaluation short; the full half is saved for calibration and reporting.
    # In a hyperparameter search every epoch is evaluated, also when --stop-epoch ends training early.
    fixed = args.stop_epoch > 0 and args.cv_inner is None
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if len(hd_test):
        ev = hd_test.sample(min(args.eval_size, len(hd_test)), random_state=args.seed)
        ev_t = ev.text.astype(str).tolist()
        ev_y = ev.class_clean.astype(int).to_numpy()
        print(f"held-out HateDay (representative): {len(hd_test):,}, "
              f"hate={int((hd_test.class_clean == 2).sum())}")
        hd_test[["tweet_id", "lang_country_hateday", "class_clean"]].to_parquet(
            Path(args.out_dir) / "hateday_test_ids.parquet", index=False)
    elif not fixed:
        raise SystemExit("nothing held out to choose the epoch: pass --stop-epoch")

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(LABELS))
    model.config.id2label = {i: l for i, l in enumerate(LABELS)}
    model.config.label2id = {l: i for i, l in enumerate(LABELS)}

    def collate(features):
        labels = torch.tensor([f.pop("labels") for f in features])
        batch = tok.pad(features, return_tensors="pt")
        batch["labels"] = labels
        return batch

    class MaskedLossTrainer(Trainer):
        """Train with cross-entropy on three-class rows and binary cross-entropy on p(hatespeech) for binary rows.

        A binary source says only hate or not hate, so it must not push its negatives towards normal rather than
        offensive. The two losses are summed and averaged over the batch.
        """
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            out = model(**inputs)
            lg = out.logits
            m3 = labels <= 2
            total, n = lg.new_zeros(()), 0
            if m3.any():
                total = total + F.cross_entropy(lg[m3], labels[m3], reduction="sum")
                n += int(m3.sum())
            if (~m3).any():
                ph = torch.softmax(lg[~m3], -1)[:, HATE_IDX].clamp(1e-6, 1 - 1e-6)
                tgt = (labels[~m3] == BIN_POS).float()
                total = total + F.binary_cross_entropy(ph, tgt, reduction="sum")
                n += int((~m3).sum())
            loss = total / max(n, 1)
            return (loss, out) if return_outputs else loss

    class Progress(TrainerCallback):
        def on_evaluate(self, a, state, control, metrics=None, **kw):
            m = metrics or {}
            print(f"[epoch {round(state.epoch)}/{int(a.num_train_epochs)}] "
                  f"AP={m.get('eval_ap_hate', float('nan')):.4f} "
                  f"AUC={m.get('eval_auc_hate', float('nan')):.4f}", flush=True)

    class StopAt(TrainerCallback):
        """End training after --stop-epoch, keeping the learning-rate schedule of --epochs."""
        def on_epoch_end(self, a, state, control, **kw):
            print(f"[epoch {round(state.epoch)}/{int(a.num_train_epochs)}] done", flush=True)
            if round(state.epoch) >= args.stop_epoch:
                control.should_training_stop = True

    steps = -(-len(texts) // args.batch_size)
    targs = TrainingArguments(
        output_dir=args.out_dir, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=128,
        learning_rate=args.lr, warmup_steps=round(args.warmup_ratio * steps * args.epochs),
        seed=args.seed, eval_strategy="no" if fixed else "epoch",
        save_strategy="no" if fixed else "epoch", save_total_limit=1,
        load_best_model_at_end=not fixed, metric_for_best_model="ap_hate", greater_is_better=True,
        bf16=torch.cuda.is_available(), logging_steps=100, report_to=[],
    )
    trainer = MaskedLossTrainer(
        model=model, args=targs,
        train_dataset=MixedDataset(texts, ys, tok),
        eval_dataset=None if fixed else MixedDataset(ev_t, ev_y, tok),
        data_collator=collate, compute_metrics=compute_metrics,
        callbacks=([StopAt()] if args.stop_epoch > 0 else []) + ([] if fixed else [Progress()]))
    trainer.train()

    report = {"n_train": len(texts), "lr": args.lr, "seed": args.seed, "epochs": args.epochs,
              "stop_epoch": args.stop_epoch, "cv_folds": args.cv_folds, "cv_fold": args.cv_fold,
              "cv_all": args.cv_all, "language": args.language, "warmup_ratio": args.warmup_ratio,
              "cv_inner": args.cv_inner, "split_seed": args.split_seed,
              # AP of p(hatespeech) on the validation tweets after each epoch, when they were evaluated.
              "ap_by_epoch": {str(round(h["epoch"])): h["eval_ap_hate"]
                              for h in trainer.state.log_history if "eval_ap_hate" in h},
              "sources": {s: bool(getattr(args, f"use_{s}")) for s in
                          ("hateday", "hatexplain", "es_superset", "ar_superset", "ar_mlma")}}
    if len(hd_test):
        # Scores of every held-out tweet, with the model as it ends training.
        pr = trainer.predict(MixedDataset(hd_test.text.astype(str).tolist(),
                                          hd_test.class_clean.astype(int).to_numpy(), tok))
        e = np.exp(pr.predictions - pr.predictions.max(-1, keepdims=True))
        pp = e / e.sum(-1, keepdims=True)
        y = (hd_test.class_clean.to_numpy() == HATE_IDX).astype(int)
        report["ap_hate"], report["auc_hate"] = ap_auc(y, pp[:, HATE_IDX])
        if args.heldout_out:
            sc = hd_test[["tweet_id", "lang_country_hateday", "class_clean"]].copy()
            sc["p_hate"], sc["p_off"] = pp[:, HATE_IDX], pp[:, 1]
            sc["fold"] = args.cv_fold
            Path(args.heldout_out).parent.mkdir(parents=True, exist_ok=True)
            sc.to_parquet(args.heldout_out, index=False)
            print(f"held-out scores -> {args.heldout_out}")
    if not args.no_save_model:
        trainer.save_model(args.out_dir)
        tok.save_pretrained(args.out_dir)
    json.dump(report, open(Path(args.out_dir) / "report.json", "w"), indent=2)
    import shutil
    for c in Path(args.out_dir).glob("checkpoint-*"):
        shutil.rmtree(c)
    print(f"AP {report.get('ap_hate', float('nan')):.4f}  AUC {report.get('auc_hate', float('nan')):.4f} "
          f"-> {args.out_dir}")


if __name__ == "__main__":
    main()

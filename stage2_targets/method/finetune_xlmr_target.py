"""Fine-tune XLM-R as the stage-2 multi-label classifier of the groups a post names, on HateXplain.
Usage: python stage2_targets/method/finetune_xlmr_target.py --dataset resources/hatexplain/dataset.json \\
           --divisions resources/hatexplain/post_id_divisions.json --out-dir results/models/xlmr_target
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hatexplain_targets import TARGET_MAP, majority_targets  # noqa: E402
from target_model import GROUPS, REPORTABLE  # noqa: E402


def load_mhc(path: str, train_frac: float, seed: int) -> tuple[tuple, tuple]:
    """Read Multilingual HateCheck as extra training data, split by template so that the two parts share none.

    :param path: [str] HateCheck file of one language.
    :param train_frac: [float] Share of the templates that goes to training.
    :param seed: [int] Seed of the template split.
    :return: [tuple] Texts and label matrix of the training part, then of the validation part.
    """
    df = pd.read_csv(path)
    ident = df["target_ident"].astype(str).str.strip().str.lower()
    # Identities outside the taxonomy are dropped: an all-zero label would teach that a sentence naming a group
    # names none. French `refugees` counts as `immigrants`.
    ALIAS = {"refugees": "immigrants"}
    mapped = ident.map(lambda s: ALIAS.get(s, s)).map({g.lower(): g for g in GROUPS})
    # Cases with no identity at all stay, as negatives: their all-zero label is correct.
    no_identity = df["target_ident"].isna()
    keep = mapped.notna() | no_identity
    if (~keep).any():
        print(f"MHC {path}: dropped {int((~keep).sum())} cases with an identity outside the "
              f"taxonomy ({sorted(ident[~keep].unique())})")
    df = df[keep].copy()
    df["mapped"] = mapped[keep]

    templates = sorted(df["templ_id"].dropna().unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(templates)
    cut = int(len(templates) * train_frac)
    train_t = set(templates[:cut])

    def pack(sub):
        """Texts and multi-label targets of a set of HateCheck cases."""
        texts = sub["test_case"].astype(str).tolist()
        labels = np.zeros((len(sub), len(GROUPS)), dtype=np.float32)
        for i, g in enumerate(sub["mapped"]):
            if isinstance(g, str):
                labels[i, GROUPS.index(g)] = 1.0
        return texts, labels

    in_train = df["templ_id"].isin(train_t)
    return pack(df[in_train]), pack(df[~in_train])


def build_labels(data: dict, ids: list[str], min_agree: int) -> tuple[list[str], np.ndarray]:
    """Build the texts and the label matrix of HateXplain posts: a group is positive when min_agree annotators name it.

    :param data: [dict] HateXplain dataset, by post id.
    :param ids: [list] Post ids to use.
    :param min_agree: [int] Annotators that must name a group.
    :return: [tuple] Texts, and a 0/1 matrix with one column per group in GROUPS.
    """
    texts, labels = [], []
    for pid in ids:
        rec = data[pid]
        texts.append(" ".join(rec["post_tokens"]))
        human = {TARGET_MAP[t] for t in majority_targets(rec, min_agree) if t in TARGET_MAP}
        labels.append([1.0 if g in human else 0.0 for g in GROUPS])
    return texts, np.array(labels, dtype=np.float32)


class TargetDataset(Dataset):
    """Tokenised texts with their label rows; padding is left to the collator, per batch."""

    def __init__(self, texts, labels, tokenizer, max_length=128, mask=None):
        self.enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.labels = labels
        self.mask = mask          # 1 where a label counts in the loss; None means every label counts

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        if self.mask is not None:
            item["label_mask"] = torch.tensor(self.mask[i])
        return item


def precision_recall_f1(pred: np.ndarray, gold: np.ndarray) -> tuple[float, float, float]:
    """Compute precision, recall and F1 of boolean predictions against boolean truth.

    :param pred: [np.ndarray] Predictions.
    :param gold: [np.ndarray] Truth.
    :return: [tuple] Precision, recall and F1, each 0 when undefined.
    """
    tp = int((pred & gold).sum())
    fp = int((pred & ~gold).sum())
    fn = int((~pred & gold).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def tune_thresholds(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Find the threshold of each group that maximises its F1, on a grid of step 0.05.

    :param logits: [np.ndarray] Logits, one column per group.
    :param labels: [np.ndarray] Labels, one column per group.
    :return: [np.ndarray] Threshold of each group.
    """
    probs = 1 / (1 + np.exp(-logits))
    thresholds = np.full(len(GROUPS), 0.5)
    for j in range(len(GROUPS)):
        gold = labels[:, j] >= 0.5
        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.05, 0.96, 0.05):
            f1 = precision_recall_f1(probs[:, j] >= t, gold)[2]
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[j] = best_t
    return thresholds


def save_thresholds(out_dir: str | Path, tuned: np.ndarray, declared: float | None) -> np.ndarray:
    """Write the thresholds of the model to thresholds.json: the tuned ones, or one declared value for every group.

    With a declared value, the tuned thresholds go to thresholds_tuned_on_val.json.

    :param out_dir: [str | Path] Folder of the model.
    :param tuned: [np.ndarray] Thresholds tuned on val, one per group in GROUPS order.
    :param declared: [float | None] Threshold for every group, or None to use the tuned ones.
    :return: [np.ndarray] Thresholds written to thresholds.json.
    """
    files = {"thresholds.json": tuned}
    if declared is not None:
        files = {"thresholds.json": np.full(len(GROUPS), declared), "thresholds_tuned_on_val.json": tuned}
    for name, values in files.items():
        with open(Path(out_dir) / name, "w") as f:
            json.dump({g: float(t) for g, t in zip(GROUPS, values)}, f, indent=2)
    return files["thresholds.json"]


def compute_metrics(eval_pred) -> dict:
    """Compute the macro-F1 at 0.5 over the reportable groups, the metric that selects the epoch.

    :param eval_pred: [tuple] Logits and labels, as the Trainer passes them.
    :return: [dict] The macro-F1 under the name the Trainer reads.
    """
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))
    f1s = [precision_recall_f1(probs[:, j] >= 0.5, labels[:, j] >= 0.5)[2]
           for j, g in enumerate(GROUPS) if g in REPORTABLE]
    return {"macro_f1_6groups": float(np.mean(f1s))}


def per_group_f1(probs: np.ndarray, labels: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    """Compute precision, recall and F1 in percent of each group at its own threshold.

    :param probs: [np.ndarray] Probabilities, one column per group.
    :param labels: [np.ndarray] Labels, one column per group.
    :param thresholds: [np.ndarray] Threshold of each group.
    :return: [list] One dict per group.
    """
    rows = []
    for j, g in enumerate(GROUPS):
        gold = labels[:, j] >= 0.5
        p, r, f1 = precision_recall_f1(probs[:, j] >= thresholds[j], gold)
        rows.append({"group": g, "n_human": int(gold.sum()), "threshold": round(float(thresholds[j]), 2),
                      "precision": p * 100, "recall": r * 100, "F1": f1 * 100})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--divisions", required=True)
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42,
                     help="Seeds the initialisation of the classification head and the Trainer.")
    ap.add_argument("--min-agree", type=int, default=2)
    ap.add_argument("--add-mhc", nargs="*", default=[],
                     help="Languages of Multilingual HateCheck to add to training, e.g. `arabic`, split by "
                          "template.")
    ap.add_argument("--mhc-dir", default="resources/hatecheck")
    ap.add_argument("--mhc-train-frac", type=float, default=0.8)
    ap.add_argument("--no-save-model", action="store_true",
                     help="Do not write the model weights (for a hyperparameter sweep).")
    ap.add_argument("--out-dir", default="results/models/xlmr_target")
    ap.add_argument("--declared-threshold", type=float, default=None,
                    help="Use this threshold for every group instead of the ones tuned on val, which are then "
                         "saved to thresholds_tuned_on_val.json.")
    ap.add_argument("--extra-train-csv", nargs="*", default=[],
                     help="Labelled examples added to training only: a `text` column and one 0/1 column per group.")
    ap.add_argument("--extra-positive-only", action="store_true",
                     help="Extra examples teach only their positive labels: the loss ignores their zeros, and "
                          "rows with no positive are dropped.")
    ap.add_argument("--predict-csv", default=None,
                     help="After training, score this file (columns `text` and `row_id`) with the best epoch.")
    ap.add_argument("--predict-out", default=None, help="Where --predict-csv scores are written.")
    args = ap.parse_args()

    data = json.load(open(args.dataset))
    divisions = json.load(open(args.divisions))

    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                               Trainer, TrainerCallback, TrainingArguments, set_seed)

    class EpochProgressCallback(TrainerCallback):
        """Print one progress line per epoch, after evaluation."""

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            total = int(args.num_train_epochs)
            done = round(state.epoch)
            metrics = metrics or {}
            parts = [f"[epoch {done}/{total}]"]
            if "eval_loss" in metrics:
                parts.append(f"eval_loss={metrics['eval_loss']:.4f}")
            if "eval_macro_f1_6groups" in metrics:
                parts.append(f"macro_f1={metrics['eval_macro_f1_6groups']:.4f}")
            print(" ".join(parts), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def collate_fn(features):
        labels = torch.stack([f.pop("labels") for f in features])
        mask = torch.stack([f.pop("label_mask") for f in features]) if "label_mask" in features[0] else None
        batch = tokenizer.pad(features, return_tensors="pt")
        batch["labels"] = labels
        if mask is not None:
            batch["label_mask"] = mask
        return batch

    # Seeded before from_pretrained: the new classification head is drawn from the global generator.
    set_seed(args.seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(GROUPS), problem_type="multi_label_classification",
    )

    train_texts, train_labels = build_labels(data, divisions["train"], args.min_agree)
    val_texts, val_labels = build_labels(data, divisions["val"], args.min_agree)
    for lang in args.add_mhc:
        (mt, ml), (vt, vl) = load_mhc(f"{args.mhc_dir}/hatecheck_{lang}.csv",
                                       args.mhc_train_frac, args.seed)
        train_texts, train_labels = train_texts + mt, np.vstack([train_labels, ml])
        val_texts, val_labels = val_texts + vt, np.vstack([val_labels, vl])
        print(f"MHC {lang}: +{len(mt)} train, +{len(vt)} val (disjoint templates)")
    train_mask = np.ones_like(train_labels)
    for path in args.extra_train_csv:
        extra = pd.read_csv(path)
        lab = extra[GROUPS].to_numpy(dtype=np.float32)
        if args.extra_positive_only:
            keep = lab.sum(axis=1) > 0
            extra, lab = extra[keep], lab[keep]
            mask = lab.copy()
        else:
            mask = np.ones_like(lab)
        train_texts = train_texts + extra["text"].astype(str).tolist()
        train_labels = np.vstack([train_labels, lab])
        train_mask = np.vstack([train_mask, mask])
        print(f"extra training {path}: +{len(extra)} examples"
              + (" (positive labels only)" if args.extra_positive_only else "") + ", positives "
              + ", ".join(f"{g}={int(extra[g].sum())}" for g in GROUPS if extra[g].sum()))

    masked = bool((train_mask == 0).any())
    train_ds = TargetDataset(train_texts, train_labels, tokenizer, mask=train_mask if masked else None)
    val_ds = TargetDataset(val_texts, val_labels, tokenizer)

    # The Trainer takes warmup steps only: the ratio is converted.
    steps_per_epoch = -(-len(train_ds) // args.batch_size)  # ceil
    warmup_steps = round(args.warmup_ratio * steps_per_epoch * args.epochs)

    training_args = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        seed=args.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1_6groups",
        greater_is_better=True,
        bf16=torch.cuda.is_available(),
        logging_steps=50,
        report_to=[],
    )
    trainer_cls = Trainer
    if masked:
        class MaskedTrainer(Trainer):
            """Average the binary cross-entropy over the labels that count (label_mask == 1)."""

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                labels = inputs.pop("labels")
                mask = inputs.pop("label_mask", None)
                outputs = model(**inputs)
                logits = outputs.logits
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, labels.to(logits.dtype), reduction="none")
                if mask is not None:
                    mask = mask.to(logits.dtype)
                    loss = (loss * mask).sum() / mask.sum().clamp(min=1)
                else:
                    loss = loss.mean()
                inputs["labels"] = labels
                return (loss, outputs) if return_outputs else loss

        trainer_cls = MaskedTrainer

    trainer = trainer_cls(model=model, args=training_args, train_dataset=train_ds,
                           eval_dataset=val_ds, data_collator=collate_fn,
                           compute_metrics=compute_metrics,
                           callbacks=[EpochProgressCallback()])
    trainer.train()

    # From here on the best epoch scores, restored by load_best_model_at_end.
    val_logits = trainer.predict(val_ds).predictions
    thresholds = tune_thresholds(val_logits, val_labels)
    val_probs = 1 / (1 + np.exp(-val_logits))
    val_report = per_group_f1(val_probs, val_labels, thresholds)

    if args.predict_csv:
        to_score = pd.read_csv(args.predict_csv)
        score_ds = TargetDataset(to_score["text"].astype(str).tolist(),
                                 np.zeros((len(to_score), len(GROUPS)), dtype=np.float32), tokenizer)
        score_probs = 1 / (1 + np.exp(-trainer.predict(score_ds).predictions))
        scored = pd.DataFrame(score_probs, columns=[f"p_{g}" for g in GROUPS])
        scored.insert(0, "row_id", to_score["row_id"].to_numpy())
        Path(args.predict_out).parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.predict_out, index=False)
        print(f"scored {len(scored)} rows of {args.predict_csv} -> {args.predict_out}")

    val_df = pd.DataFrame(val_report).sort_values("F1", ascending=False)
    print("\n=== val, thresholds tuned on val itself (upper bound, not the reported number) ===")
    print(val_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if not args.no_save_model:
        trainer.save_model(args.out_dir)
        tokenizer.save_pretrained(args.out_dir)
    save_thresholds(args.out_dir, thresholds, args.declared_threshold)
    val_df.to_csv(Path(args.out_dir) / "val_report.csv", index=False)

    for ckpt in Path(args.out_dir).glob("checkpoint-*"):
        shutil.rmtree(ckpt)
    if args.no_save_model:
        print(f"\nTuned thresholds and val report saved -> {args.out_dir} "
              f"(model weights skipped, --no-save-model)")
    else:
        print(f"\nModel and tuned thresholds saved -> {args.out_dir} "
              f"(Trainer's intermediate checkpoint-* dirs removed -- optimizer state alone "
              f"triples a large model's footprint, and inference only needs what save_model "
              f"already wrote)")


if __name__ == "__main__":
    main()

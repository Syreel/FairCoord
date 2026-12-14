"""Draw the train and eval loss of the target classifier per epoch beside its eval macro-F1, the chosen epoch ringed.
Usage: python plotting/plot_finetune_loss.py   (figures/xlmr_target_final.png)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
# Imported first: it selects the non-interactive backend and installs the shared rcParams.
import figure_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {"train": fs.BLUE, "eval": fs.VERMILLION, "f1": fs.ORANGE}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics-csv", default="results/stage2_targets/training_metrics.csv",
                    help="Per-epoch metrics of the training run (kind, epoch, loss, macro_f1_6groups).")
    ap.add_argument("--out", default="figures/xlmr_target_final.png", help="Output PNG path.")
    args = ap.parse_args()

    m = pd.read_csv(args.metrics_csv)
    tr, ev = m[m.kind == "train"], m[m.kind == "eval"]
    train_epochs, train_loss = tr.epoch.tolist(), tr.loss.tolist()
    eval_epochs, eval_loss = ev.epoch.tolist(), ev.loss.tolist()
    eval_f1 = ev.macro_f1_6groups.tolist()
    best_idx = max(range(len(eval_f1)), key=lambda i: eval_f1[i])
    best_epoch = eval_epochs[best_idx]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=fs.figsize(6.4 * 2, 4.4))
    ax.plot(train_epochs, train_loss, color=PALETTE["train"], linewidth=fs.lw(1.5), label="Train loss (per logging step)")
    ax.plot(eval_epochs, eval_loss, color=PALETTE["eval"], linewidth=fs.lw(2), marker="o", markersize=fs.lw(6), label="Eval loss (per epoch)")
    ax.scatter([best_epoch], [eval_loss[best_idx]], s=140 * fs.lw(1) ** 2, facecolors="none", edgecolors=PALETTE["eval"], linewidths=fs.lw(2), zorder=5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train against eval loss")
    ax.legend()
    ax.grid()

    ax2.plot(eval_epochs, eval_f1, color=PALETTE["f1"], linewidth=fs.lw(2), marker="o", markersize=fs.lw(6),
             label="Eval macro-f1 (6 groups)")
    # The ring is named in the legend: a text label next to it collides with the curve.
    ax2.scatter([best_epoch], [eval_f1[best_idx]], s=140 * fs.lw(1) ** 2, facecolors="none", edgecolors=PALETTE["f1"],
                linewidths=fs.lw(2), zorder=5, label=f"Selected checkpoint (epoch {best_epoch:g})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro-f1")
    ax2.set_title("Eval macro-f1, the model-selection metric")
    ax2.legend()
    ax2.grid()

    fig.tight_layout()
    fs.save(fig, args.out,
            title="Fine-tuning the stage-2 target classifier, epoch by epoch",
            note="The ring marks the epoch that was kept. It is chosen on macro-F1 over the six "
                 "evaluable groups and not on eval loss: two of the eight labels are so rare "
                 "that predicting them absent keeps the loss low while saying nothing about "
                 "the groups that carry the results, so the two curves need not agree.")
    print(f"Selected epoch {best_epoch:g}: eval_loss={eval_loss[best_idx]:.4f}, macro_f1={eval_f1[best_idx]:.4f} "
          f"(final epoch {eval_epochs[-1]:g}: eval_loss={eval_loss[-1]:.4f}, macro_f1={eval_f1[-1]:.4f})")


if __name__ == "__main__":
    main()

"""Score p(hatespeech) and p(offensive) on the posts the stage-2 target detector selected in one corpus.
Usage: python stage3_hate/method/run_hate_detection.py --corpus venezuela1_full --model-dir <model> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_model import class_index, load_for_inference, score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Any corpus name: it only builds the two input paths.
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--target-dir", default="results/stage2_targets", help="Folder of the stage-2 files.")
    ap.add_argument("--posts-dir", default="datasets")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    st = pd.read_csv(f"{args.target_dir}/{args.corpus}.csv")
    src = pd.read_csv(f"{args.posts_dir}/{args.corpus}_posts.csv", usecols=["id", "text"])
    # No language filter: a corpus carries several languages, each read by its own stage-2 model.
    df = st.merge(src, on="id", how="left")
    df["text"] = df["text"].fillna("")
    sel = df["n_groups"] > 0
    print(f"{args.corpus}: {len(df):,} posts, {int(sel.sum()):,} selected by stage 2 "
          f"({sel.mean() * 100:.1f}%)")

    tok, model, device = load_for_inference(args.model_dir)
    probs = score(df.loc[sel, "text"].astype(str).tolist(), model, tok, device, args.batch_size, "selected")
    # Posts stage 2 did not select keep NaN scores: never scored is not the same as scoring zero.
    for col, name in [("p_hate", "hatespeech"), ("p_offensive", "offensive")]:
        df[col] = np.nan
        df.loc[sel, col] = probs[:, class_index(model.config, name)].astype(np.float32)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.out_dir) / f"{args.corpus}.csv"
    df.drop(columns=["text"]).to_csv(out, index=False)
    print(f"\n{int(sel.sum()):,} posts scored -> {out}")

    p = df.loc[sel, "p_hate"]
    print(f"  p_hate: median {p.median():.4f}, p90 {p.quantile(.9):.4f}, p99 {p.quantile(.99):.4f}")
    for t in (0.5, 0.8):
        print(f"  share above {t}: {(p >= t).mean() * 100:.2f}%")


if __name__ == "__main__":
    main()

"""Score the posts of one language of an operation with its target model (stage 2), in resumable shards.
Usage: python stage2_targets/method/run_target_detection.py --posts-csv datasets/venezuela1_full_posts.csv \\
           --language en --out results/stage2_targets/by_language/venezuela1_full_en.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from target_model import GROUPS, MODEL_BY_LANG, load_thresholds, prob_column  # noqa: E402

KEEP = ["id", "user", "community", "language", "created", "isControl", "contentType"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--posts-csv", required=True)
    ap.add_argument("--language", required=True, choices=list(MODEL_BY_LANG),
                    help="Language of the posts to score; it selects the model.")
    ap.add_argument("--models-dir", default="results/models")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=50_000, help="Rows per checkpoint shard.")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=128)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(args.models_dir) / MODEL_BY_LANG[args.language]
    thr = load_thresholds(model_dir)
    thresholds = np.array([thr[g] for g in GROUPS])
    out_path = Path(args.out)
    parts_dir = out_path.with_suffix("").with_name(out_path.stem + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)

    print(f"reading {args.posts_csv} ...", flush=True)
    df = pd.read_csv(args.posts_csv)
    before = len(df)
    df = df[df["language"] == args.language].reset_index(drop=True)
    print(f"language filter '{args.language}': {len(df):,} of {before:,} rows kept")

    n_chunks = -(-len(df) // args.chunk_size)
    shards = [parts_dir / f"part_{c:05d}.parquet" for c in range(n_chunks)]
    chunks = [df.iloc[c * args.chunk_size:(c + 1) * args.chunk_size] for c in range(n_chunks)]
    # A shard on disk is reused only if it holds exactly the posts of its chunk, so a changed input or chunk size
    # rescores it instead of losing or repeating posts.
    done = {c for c in range(n_chunks) if shards[c].exists()
            and pd.read_parquet(shards[c], columns=["id"])["id"].reset_index(drop=True)
            .equals(chunks[c]["id"].reset_index(drop=True))}
    print(f"{len(df):,} posts, {n_chunks} shards, {len(done)} already on disk", flush=True)

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    if device == "cpu":
        print("WARNING: running on CPU, this will take many hours.")

    t0 = time.time()
    for c in range(n_chunks):
        if c in done:
            continue
        sub = chunks[c]
        texts = sub["text"].astype(str).tolist()
        logits = []
        with torch.no_grad():
            for i in range(0, len(texts), args.batch_size):
                b = tok(texts[i:i + args.batch_size], truncation=True,
                        max_length=args.max_length, padding=True, return_tensors="pt").to(device)
                logits.append(model(**b).logits.float().cpu().numpy())
        # Multi-label: one sigmoid per group, so a post can name several groups or none.
        probs = 1 / (1 + np.exp(-np.concatenate(logits)))

        res = sub[KEEP].copy()
        hits = probs >= thresholds
        for j, g in enumerate(GROUPS):
            res[prob_column(g)] = probs[:, j].astype(np.float32)
        # The decision as a "|"-joined string, empty when the post names no group; the probabilities stay beside it.
        res["groups"] = ["|".join(g for j, g in enumerate(GROUPS) if row[j]) for row in hits]
        res["n_groups"] = hits.sum(axis=1)
        res.to_parquet(shards[c], index=False)

        elapsed = time.time() - t0
        # Time left from the shards scored in this run, not the resumed ones.
        scored = sum(1 for k in range(c + 1) if k not in done)
        left = (n_chunks - c - 1 - len(done - set(range(c + 1)))) * elapsed / scored
        print(f"  shard {c + 1}/{n_chunks}  ({elapsed / 60:.1f} min elapsed, "
              f"~{left / 60:.0f} min left)", flush=True)

    full = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_path, index=False)

    print(f"\n{len(full):,} posts scored -> {out_path}")
    hit = full["n_groups"] > 0
    print(f"posts with at least one group: {hit.sum():,} ({hit.mean() * 100:.1f}%)")
    print("\nper group (thresholded):")
    for g in GROUPS:
        n = full["groups"].str.contains(g, regex=False).sum()
        print(f"  {g:<20} {n:>9,}  ({n / len(full) * 100:>5.2f}%)")
    print(f"\nShards kept in {parts_dir} for resuming; delete them once the CSV is verified.")


if __name__ == "__main__":
    main()

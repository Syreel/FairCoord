"""Estimate how many posts stage 3 would flag among those stage 2 discards, from a sample of each operation.
Usage: python stage3_hate/benchmarks/discarded_hate.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage3_hate/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402
from ensemble_model import class_index, hate_thresholds, load_for_inference, score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--model-dir", default="results/models/xlmr_hate_v5ens")
    ap.add_argument("--sample", type=int, default=20000, help="Discarded posts scored per corpus.")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/stage3_hate/benchmarks/discarded_hate.csv")
    ap.add_argument("--posts-out", default="results/stage3_hate/benchmarks/discarded_hate_flagged.csv")
    args = ap.parse_args()

    tok, model, dev = load_for_inference(args.model_dir)
    hate_idx = class_index(model.config, "hatespeech")
    thr = hate_thresholds(args.model_dir)

    rows, flagged = [], []
    for corpus in args.corpora:
        d = pd.read_csv(f"{args.hate_dir}/{corpus}_full.csv", low_memory=False,
                        usecols=["id", "user", "community", "language", "isControl", "n_groups", "is_hate"])
        d = d[d["language"].isin(list(thr))]
        sel, disc = d[d["n_groups"] > 0], d[d["n_groups"] == 0]
        s = disc.sample(min(args.sample, len(disc)), random_state=args.seed)
        text = pd.read_csv(f"datasets/{corpus}_full_posts.csv", usecols=["id", "text"])
        s = s.merge(text, on="id", how="left")
        s["text"] = s["text"].fillna("").astype(str)
        s["p_hate"] = score(s["text"].tolist(), model, tok, dev, args.batch_size, corpus)[:, hate_idx]
        s["flag"] = s["p_hate"] >= s["language"].map(thr)
        r = len(rows)
        for side, m_sel, m_s in (("all", np.ones(len(sel), bool), np.ones(len(s), bool)),
                                 ("coordinated", ~sel["isControl"].astype(bool).to_numpy(),
                                  ~s["isControl"].astype(bool).to_numpy()),
                                 ("control", sel["isControl"].astype(bool).to_numpy(),
                                  s["isControl"].astype(bool).to_numpy())):
            n_disc = int((disc["isControl"].astype(bool) == (side == "control")).sum()) if side != "all" else len(disc)
            rate = s.loc[m_s, "flag"].mean()
            inside = int((sel.loc[m_sel, "is_hate"] == True).sum())
            outside = rate * n_disc
            rows.append({"corpus": corpus, "side": side, "selected_posts": int(m_sel.sum()),
                         "flagged_inside": inside, "discarded_posts": n_disc,
                         "sampled": int(m_s.sum()), "flagged_in_sample": int(s.loc[m_s, "flag"].sum()),
                         "rate_discarded": rate, "flagged_outside_est": outside,
                         "share_outside": outside / (outside + inside) if outside + inside else np.nan})
        for lang, x in s.groupby("language"):
            rows.append({"corpus": corpus, "side": f"language {lang}", "sampled": len(x),
                         "flagged_in_sample": int(x["flag"].sum()), "rate_discarded": x["flag"].mean()})
        flagged.append(s[s["flag"]].assign(corpus=corpus))
        r = rows[r]
        print(f"{corpus}: discarded flag rate {r['rate_discarded']:.3%}, "
              f"outside ~{r['flagged_outside_est']:.0f} vs inside {r['flagged_inside']} "
              f"({r['share_outside']:.0%} outside)")

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    f = pd.concat(flagged, ignore_index=True)
    Path(args.posts_out).parent.mkdir(parents=True, exist_ok=True)
    f[["corpus", "id", "user", "community", "isControl", "language", "p_hate", "text"]].to_csv(args.posts_out, index=False)
    pd.set_option("display.width", 220)
    print("\n" + out.round(4).to_string(index=False) + f"\n-> {args.out}\n-> {args.posts_out}")


if __name__ == "__main__":
    main()

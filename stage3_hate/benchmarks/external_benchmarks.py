"""Score stage-3 hate classifiers on Davidson, Measuring Hate Speech, HateXplain (Borkan's metrics) and HateCheck.
Usage: python stage3_hate/benchmarks/external_benchmarks.py [--models <model folder> ...]   (results/stage3_hate/ensemble/)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage2_targets/method"))
sys.path.insert(0, str(ROOT / "stage3_hate/method"))
sys.path.insert(0, str(ROOT / "classification_fairness"))
from chain_fairness import FILES, auc, borkan, hatexplain_test_by_group, power_mean  # noqa: E402
from ensemble_model import class_index, load_for_inference, score  # noqa: E402
from finetune_xlmr_hate import ap_auc  # noqa: E402
from target_model import mhs_comments  # noqa: E402

# Hate-vs-rest AUC on Davidson of the earlier max-combination instrument: the bar to beat.
BAR = 0.825
# Fewest posts of a group on HateXplain for Borkan's metrics.
MIN_GROUP = 20


def load_benchmarks(args) -> dict[str, dict]:
    """Read the four benchmarks: for each, its texts and the labels the tables need.

    :param args: [argparse.Namespace] Paths of the benchmarks.
    :return: [dict] Benchmark name -> texts and labels; HateCheck once per language (hatecheck_<language>).
    """
    d = pd.read_csv(args.davidson)
    out = {"davidson": {"texts": d["tweet"].astype(str).tolist(), "hate": (d["class"] == 0).to_numpy(),
                        "offensive": (d["class"] == 1).to_numpy()}}
    g = mhs_comments(args.mhs, {"hs": "hatespeech", "insult": "insult"})
    # Annotators label 0/1/2: at least 1.5 is a clear majority for hate, under 0.5 for not; the band between is dropped.
    keep = (g["hs"] >= 1.5) | (g["hs"] < 0.5)
    out["mhs"] = {"texts": g.loc[keep, "text"].astype(str).tolist(), "hate": (g.loc[keep, "hs"] >= 1.5).to_numpy(),
                  "insulting": (g.loc[keep, "insult"] >= 1.0).to_numpy(), "dropped": int((~keep).sum())}
    h = hatexplain_test_by_group(args.hatexplain, args.divisions)
    out["hatexplain"] = {"texts": h["text"].astype(str).tolist(), "hate": h["y"].to_numpy().astype(bool),
                         "group": h["group"]}
    for lang, fname in FILES.items():
        c = pd.read_csv(Path(args.hatecheck_dir) / fname)
        out[f"hatecheck_{lang}"] = {"texts": c["test_case"].astype(str).tolist(),
                                    "hate": c["label_gold"].eq("hateful").to_numpy()}
    return out


def hate_probabilities(benchmarks: dict[str, dict], model_dir: str, batch: int, hatecheck_batch: int) -> dict:
    """Score p(hatespeech) on every benchmark, loading the model once.

    :param benchmarks: [dict] Output of load_benchmarks.
    :param model_dir: [str] Model folder or ensemble folder.
    :param batch: [int] Texts per batch on Davidson, Measuring Hate Speech and HateXplain.
    :param hatecheck_batch: [int] Texts per batch on HateCheck.
    :return: [dict] Benchmark name -> one probability per text.
    """
    tok, model, dev = load_for_inference(model_dir)
    hate = class_index(model.config, "hatespeech")
    p = {name: score(b["texts"], model, tok, dev, hatecheck_batch if name.startswith("hatecheck") else batch)[:, hate]
         for name, b in benchmarks.items()}
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return p


def tables(benchmarks: dict[str, dict], scores: dict[str, dict]) -> dict[str, pd.DataFrame]:
    """Build the four tables of results from the scores of every model.

    :param benchmarks: [dict] Output of load_benchmarks.
    :param scores: [dict] Model name -> output of hate_probabilities.
    :return: [dict] Output name (davidson, mhs, borkan, hatecheck_ap) -> table.
    """
    rows = {"davidson": [], "mhs": [], "borkan": [], "hatecheck_ap": []}
    dv, mh, hx = benchmarks["davidson"], benchmarks["mhs"], benchmarks["hatexplain"]
    for name, p in scores.items():
        a_rest = auc(p["davidson"], dv["hate"])
        keep = dv["hate"] | dv["offensive"]
        rows["davidson"].append({"model": name, "auc_hate_vs_rest": a_rest,
                                 "auc_hate_vs_offensive": auc(p["davidson"][keep], dv["hate"][keep]),
                                 "beats_bar": a_rest >= BAR})
        keep = mh["hate"] | mh["insulting"]
        rows["mhs"].append({"model": name, "auc_hate_vs_rest": auc(p["mhs"], mh["hate"]),
                            "auc_hate_vs_insulting": auc(p["mhs"][keep], mh["hate"][keep])})
        for g in sorted(x for x in hx["group"].unique() if isinstance(x, str)):
            in_g = (hx["group"] == g).to_numpy()
            r = borkan(p["hatexplain"], hx["hate"], in_g) if in_g.sum() >= MIN_GROUP else None
            if r is not None:
                rows["borkan"].append({"model": name, "group": g, "n": r["n_subgroup"],
                                       "subgroup_auc": r["subgroup_auc"], "bpsn": r["bpsn_auc"],
                                       "bnsp": r["bnsp_auc"]})
        for lang in FILES:
            y = benchmarks[f"hatecheck_{lang}"]["hate"].astype(int)
            a, u = ap_auc(y, p[f"hatecheck_{lang}"])
            rows["hatecheck_ap"].append({"model": name, "language": lang, "cases": len(y), "hateful": int(y.sum()),
                                         "ap": a, "auc": u, "ap_pct": 100 * a})
    return {k: pd.DataFrame(v) for k, v in rows.items()}


def score_table(benchmarks: dict[str, dict], scores: dict[str, dict]) -> pd.DataFrame:
    """Put the score of every post, model and benchmark in one long table.

    :param benchmarks: [dict] Output of load_benchmarks.
    :param scores: [dict] Model name -> output of hate_probabilities.
    :return: [pd.DataFrame] Columns benchmark, row (position in the benchmark as read), hate (gold), model, p_hate.
    """
    return pd.concat([pd.DataFrame({"benchmark": name, "row": np.arange(len(p[name])), "hate": b["hate"],
                                    "model": model, "p_hate": p[name]})
                      for model, p in scores.items() for name, b in benchmarks.items()], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["results/models/xlmr_hate_v5cv", "results/models/xlmr_hate_v5ens"])
    ap.add_argument("--davidson", default="resources/hatexplain/davidson.csv")
    ap.add_argument("--mhs", default="resources/measuring_hate_speech/mhs.parquet")
    ap.add_argument("--hatexplain", default="resources/hatexplain/dataset.json")
    ap.add_argument("--divisions", default="resources/hatexplain/post_id_divisions.json")
    ap.add_argument("--hatecheck-dir", default="resources/hatecheck")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hatecheck-batch-size", type=int, default=128)
    ap.add_argument("--out-dir", default="results/stage3_hate/ensemble")
    args = ap.parse_args()

    benchmarks = load_benchmarks(args)
    dv, mh = benchmarks["davidson"], benchmarks["mhs"]
    print(f"Davidson: {len(dv['texts']):,} tweets, {dv['hate'].sum():,} hate, {dv['offensive'].sum():,} offensive")
    print(f"Measuring Hate Speech: {len(mh['texts']):,} comments ({mh['hate'].sum():,} hate), "
          f"{mh['dropped']:,} in the disagreement band dropped")
    print(f"HateXplain test: {len(benchmarks['hatexplain']['texts']):,} rows, one per post and group")

    scores = {Path(md).name: hate_probabilities(benchmarks, md, args.batch_size, args.hatecheck_batch_size)
              for md in args.models}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables(benchmarks, scores).items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")
        if name == "borkan":
            for model, d in t.groupby("model", sort=False):
                print(model, "generalised mean p=-5: " + ", ".join(
                    f"{m} {power_mean(d[m].tolist()):.3f}" for m in ["subgroup_auc", "bpsn", "bnsp"]))
    score_table(benchmarks, scores).to_parquet(out / "external_scores.parquet", index=False)
    print(f"\nreference values: Davidson hate-vs-rest, HateXplain-BERT 0.775, Detoxify identity_attack 0.744, "
          f"max combination {BAR}; Borkan, BERT-HateXplain subgroup 0.811, BPSN 0.791, BNSP 0.864")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

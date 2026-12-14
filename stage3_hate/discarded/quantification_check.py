"""Test five quantification methods within a benchmark, and with their constants moved across benchmarks and HateDay sets.
Usage: python stage3_hate/discarded/quantification_check.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = "results/stage3_hate/discarded"
METHODS = ["CC", "PCC", "ACC", "PACC", "SLD"]
PREVS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.25]


def load_benchmarks() -> dict[str, tuple[list[str], np.ndarray]]:
    """Read the four labelled benchmarks.

    :return: [dict] Texts and boolean hate labels of each benchmark.
    """
    b = {}
    d = json.load(open("resources/hatexplain/dataset.json"))
    div = json.load(open("resources/hatexplain/post_id_divisions.json"))
    rows = []
    for pid in div["val"]:                      # val, not test: the test split is spent
        labs = [a["label"] for a in d[pid]["annotators"]]
        rows.append((" ".join(d[pid]["post_tokens"]), max(set(labs), key=labs.count)))
    t = pd.DataFrame(rows, columns=["text", "lab"])
    b["hatexplain_val (en, in-domain)"] = (t.text.tolist(), (t.lab == "hatespeech").values)

    dv = pd.read_csv("resources/hatexplain/davidson.csv")
    col = [c for c in dv.columns if c.lower() in ("class", "label")][0]
    b["davidson (en, out-of-domain)"] = (dv.tweet.astype(str).tolist(), (dv[col] == 0).values)

    a = pd.read_csv("resources/hatexplain/ar_mlma.csv")
    b["ar_mlma (ar)"] = (a.tweet.astype(str).tolist(),
                         a.sentiment.astype(str).str.contains("hateful").values)

    s = pd.read_csv("resources/spanish_hate/es_hf_102024.csv")
    s = s[s.labels.notna()]
    b["es_superset (es)"] = (s.text.astype(str).tolist(), (s.labels >= 0.5).values)
    return b


def load_hateday(path: str) -> dict[str, tuple[list[str], np.ndarray]]:
    """Read the random sample of HateDay, one entry per set of a language or country.

    :param path: [str] HateDay parquet file.
    :return: [dict] Texts and boolean hate labels of each set.
    """
    hd = pd.read_parquet(path)
    hd = hd[hd["weighted"] == 0]
    return {s: (g["text"].astype(str).tolist(), (g["class_clean"] == 2).to_numpy())
            for s, g in hd.groupby("lang_country_hateday")}


def cached_scores(cache: str, load, model_dir: str, batch_size: int) -> pd.DataFrame:
    """Read the scores of a set of labelled texts from the cache, or score them and write the cache.

    :param cache: [str] Parquet file of the scores.
    :param load: [callable] Function returning the texts and labels of each set.
    :param model_dir: [str] Folder of the model.
    :param batch_size: [int] Texts per batch.
    :return: [pd.DataFrame] One row per text: bench, p and y.
    """
    if Path(cache).exists():
        print(f"scores from the cache: {cache}")
        return pd.read_parquet(cache)
    sc = score_all(load(), model_dir, batch_size)
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    sc.to_parquet(cache, index=False)
    return sc


def calibration(p: np.ndarray, y: np.ndarray, thr: float) -> dict[str, float]:
    """Compute the constants of the adjusted estimators on labelled scores.

    :param p: [np.ndarray] Scores.
    :param y: [np.ndarray] Boolean truth.
    :param thr: [float] Threshold of CC and ACC.
    :return: [dict] tpr, fpr and the mean scores mp_pos and mp_neg.
    """
    return {"tpr": float((p[y] >= thr).mean()), "fpr": float((p[~y] >= thr).mean()),
            "mp_pos": float(p[y].mean()), "mp_neg": float(p[~y].mean())}


def transfer(sc: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Estimate the prevalence of every set with the constants of every set, its own included.

    :param sc: [pd.DataFrame] Scores: bench, p and y.
    :param thr: [float] Threshold of CC and ACC.
    :return: [pd.DataFrame] One row per pair: calibration set, estimated set, true prevalence, estimates and errors.
    """
    sets = {b: (g.p.to_numpy(), g.y.to_numpy(bool)) for b, g in sc.groupby("bench")}
    rows = []
    for a, (pa, ya) in sets.items():
        cal = calibration(pa, ya, thr)
        for b, (pb, yb) in sets.items():
            r = {"calibrated_on": a, "estimated_on": b, "true_prevalence": yb.mean()}
            for k, v in estimate(pb, cal, ya.mean(), thr).items():
                r[f"{k} estimate"], r[f"{k} abs_err"] = v, abs(v - yb.mean())
            rows.append(r)
    return pd.DataFrame(rows)


def transfer_summary(t: pd.DataFrame) -> pd.DataFrame:
    """Summarise a transfer table, within a set and across sets.

    :param t: [pd.DataFrame] Output of transfer.
    :return: [pd.DataFrame] Per method: mean absolute error (points), negative estimates and estimates made.
    """
    rows = []
    for scope, g in (("same set", t[t.calibrated_on == t.estimated_on]),
                     ("other sets", t[t.calibrated_on != t.estimated_on])):
        for k in METHODS:
            e = g[f"{k} estimate"].dropna()
            rows.append({"scope": scope, "method": k, "mean_abs_err_pp": 100 * g[f"{k} abs_err"].mean(),
                         "negative": int((e < 0).sum()), "estimates": len(e),
                         "mean_true_prevalence_pct": 100 * g["true_prevalence"].mean()})
    return pd.DataFrame(rows)


def score_all(bench: dict, model_dir: str, batch_size: int) -> pd.DataFrame:
    """Score every benchmark with a hate model.

    :param bench: [dict] Texts and labels of each benchmark.
    :param model_dir: [str] Folder of the model.
    :param batch_size: [int] Texts per batch.
    :return: [pd.DataFrame] One row per text: bench, p (p(hatespeech)) and y.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)
    mdl.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    hi = {v: k for k, v in mdl.config.id2label.items()}["hatespeech"]
    out = []
    for name, (tx, y) in bench.items():
        p = []
        with torch.no_grad():
            for i in range(0, len(tx), batch_size):
                enc = tok(tx[i:i + batch_size], truncation=True, max_length=128,
                          padding=True, return_tensors="pt").to(mdl.device)
                p.append(torch.softmax(mdl(**enc).logits, -1)[:, hi].float().cpu().numpy())
        out.append(pd.DataFrame({"bench": name, "p": np.concatenate(p), "y": y}))
        print(f"  scored {name}: n={len(y):,}, true prevalence {y.mean() * 100:.2f}%", flush=True)
    return pd.concat(out, ignore_index=True)


def sld(p: np.ndarray, train_prior: float, max_iter: int = 1000, tol: float = 1e-8) -> float:
    """Estimate the prevalence with the Saerens-Latinne-Decaestecker EM, re-estimating prior and posteriors together.

    :param p: [np.ndarray] Posteriors of the unlabelled set.
    :param train_prior: [float] Prevalence of the training data.
    :param max_iter: [int] Largest number of iterations.
    :param tol: [float] Change of the prior below which the iteration stops.
    :return: [float] Estimated prevalence.
    """
    prior = float(np.clip(p.mean(), 1e-6, 1 - 1e-6))
    tp = float(np.clip(train_prior, 1e-6, 1 - 1e-6))
    for _ in range(max_iter):
        num = (prior / tp) * p
        den = num + ((1 - prior) / (1 - tp)) * (1 - p)
        adj = num / np.clip(den, 1e-12, None)
        new = float(adj.mean())
        if abs(new - prior) < tol:
            break
        prior = new
    return prior


def estimate(p: np.ndarray, cal: dict, train_prior: float, thr: float) -> dict[str, float]:
    """Estimate the prevalence with CC, PCC, ACC, PACC and SLD.

    :param p: [np.ndarray] Scores of the unlabelled set.
    :param cal: [dict] Rates tpr, fpr and mean scores mp_pos, mp_neg of the calibration half.
    :param train_prior: [float] Prevalence of the benchmark, for SLD.
    :param thr: [float] Threshold, used only by CC and ACC.
    :return: [dict] Estimate of each method.
    """
    cc, pcc = float((p >= thr).mean()), float(p.mean())
    acc = (cc - cal["fpr"]) / (cal["tpr"] - cal["fpr"]) if cal["tpr"] > cal["fpr"] else np.nan
    pacc = ((pcc - cal["mp_neg"]) / (cal["mp_pos"] - cal["mp_neg"])
            if cal["mp_pos"] > cal["mp_neg"] else np.nan)
    return {"CC": cc, "PCC": pcc, "ACC": acc, "PACC": pacc, "SLD": sld(p, train_prior)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="results/models/xlmr_hate")
    ap.add_argument("--hateday", default="resources/hateday/hateday.parquet")
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-samples", type=int, default=100, help="Resamples per target prevalence.")
    ap.add_argument("--sample-size", type=int, default=2000)
    ap.add_argument("--thr", type=float, default=0.5, help="Threshold for CC/ACC only.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    sc = cached_scores(str(out_dir / "benchmark_scores.parquet"), load_benchmarks, args.model_dir, args.batch_size)
    hd = cached_scores(str(out_dir / "hateday_scores.parquet"), lambda: load_hateday(args.hateday),
                       args.model_dir, args.batch_size)

    rng = np.random.default_rng(args.seed)
    rows = []
    for bench, g in sc.groupby("bench"):
        pos, neg = g[g.y].p.values, g[~g.y].p.values
        # Half the benchmark calibrates the adjusted estimators, half is resampled as the
        # unlabelled set: reusing the same posts for both would flatter ACC/PACC.
        ip, ineg = rng.permutation(len(pos)), rng.permutation(len(neg))
        cp, tp_ = pos[ip[:len(pos) // 2]], pos[ip[len(pos) // 2:]]
        cn, tn = neg[ineg[:len(neg) // 2]], neg[ineg[len(neg) // 2:]]
        cal = {"tpr": float((cp >= args.thr).mean()), "fpr": float((cn >= args.thr).mean()),
               "mp_pos": float(cp.mean()), "mp_neg": float(cn.mean())}
        train_prior = float(g.y.mean())
        for target in PREVS:
            n_pos = int(round(args.sample_size * target))
            # Sampling is with replacement, so the pool only has to represent the class, not to fill the draw.
            if n_pos < 1 or len(tp_) < 30 or len(tn) < 30:
                continue
            est = {k: [] for k in ["CC", "PCC", "ACC", "PACC", "SLD"]}
            for _ in range(args.n_samples):
                s = np.concatenate([rng.choice(tp_, n_pos, replace=True),
                                    rng.choice(tn, args.sample_size - n_pos, replace=True)])
                for k, v in estimate(s, cal, train_prior, args.thr).items():
                    est[k].append(v)
            r = {"bench": bench, "true_prevalence": target}
            for k, v in est.items():
                v = np.array(v, dtype=float)
                r[f"{k} estimate"] = np.nanmean(v)
                r[f"{k} abs_err"] = np.nanmean(np.abs(v - target))
            rows.append(r)

    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "quantification.csv", index=False)
    pd.set_option("display.width", 260)
    for bench, g in out.groupby("bench"):
        print(f"\n--- {bench} ---")
        show = g[["true_prevalence"] + [f"{k} estimate" for k in ["CC", "PCC", "ACC", "PACC", "SLD"]]]
        print((show * 100).round(2).to_string(index=False))
    print("\n=== mean absolute error, in percentage points (lower is better) ===")
    err = out.groupby("bench")[[f"{k} abs_err" for k in
                                ["CC", "PCC", "ACC", "PACC", "SLD"]]].mean() * 100
    print(err.round(3).to_string())

    # The constants moved across benchmarks, and across the sets of HateDay (same day, sampling and annotation).
    for name, scores in (("benchmarks", sc), ("hateday", hd)):
        t = transfer(scores, args.thr)
        t.to_csv(out_dir / f"quantification_transfer_{name}.csv", index=False)
        summary = transfer_summary(t)
        summary.to_csv(out_dir / f"quantification_transfer_{name}_summary.csv", index=False)
        print(f"\n=== constants moved across {name} ===\n" + summary.round(3).to_string(index=False))
    print(f"\n-> {out_dir}/quantification*.csv")


if __name__ == "__main__":
    main()

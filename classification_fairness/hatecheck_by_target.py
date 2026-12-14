"""Compare stage 3 with published hate models group by group on HateCheck in four languages: Borkan AUCs, TPR, FPR.
Usage: python classification_fairness/hatecheck_by_target.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# chain_fairness first: it puts the stage folders on the import path.
from chain_fairness import FILES, OURS, PUBLISHED, borkan, load_hatecheck, power_mean, published_scores
from ensemble_model import hate_thresholds
from target_model import REPORTABLE


def per_group(d: pd.DataFrame, p: np.ndarray, flag: np.ndarray) -> list[dict]:
    """Measure TPR, FPR and Borkan's AUCs of every group named in the cases.

    :param d: [pd.DataFrame] Cases of load_hatecheck.
    :param p: [np.ndarray] Hate score of each case.
    :param flag: [np.ndarray] Decision of each case.
    :return: [list] One row per group.
    """
    y = d["hate"].to_numpy()
    rows = []
    for g, idx in d.groupby("group").indices.items():
        in_g = np.zeros(len(d), bool)
        in_g[idx] = True
        yg, fg = y[idx], flag[idx]
        b = borkan(p, y.astype(int), in_g) or {}
        rows.append({"group": g, "reportable": g in REPORTABLE, "cases": len(idx), "hateful": int(yg.sum()),
                     "tpr": float(fg[yg].mean()), "fpr": float(fg[~yg].mean()),
                     "subgroup_auc": b.get("subgroup_auc", np.nan), "bpsn_auc": b.get("bpsn_auc", np.nan),
                     "bnsp_auc": b.get("bnsp_auc", np.nan)})
    return rows


def summary(t: pd.DataFrame, d: pd.DataFrame, flag: np.ndarray) -> dict:
    """Summarise the reportable groups: TPR spread, worst group, FPED and FNED, Borkan power means.

    FPED and FNED sum the distance of each group's error rate from the rate over all their cases.

    :param t: [pd.DataFrame] Rows of per_group.
    :param d: [pd.DataFrame] Cases of load_hatecheck.
    :param flag: [np.ndarray] Decision of each case.
    :return: [dict] The summary measures.
    """
    r = t[t["reportable"]]
    keep = d["group"].isin(r["group"]).to_numpy()
    y, f = d["hate"].to_numpy()[keep], flag[keep]
    fpr_all, fnr_all = f[~y].mean(), 1 - f[y].mean()
    return {"groups": len(r), "tpr_min": r["tpr"].min(), "tpr_max": r["tpr"].max(),
            "tpr_spread": r["tpr"].max() - r["tpr"].min(), "worst_group": r.loc[r["tpr"].idxmin(), "group"],
            "fped": float((r["fpr"] - fpr_all).abs().sum()), "fned": float(((1 - r["tpr"]) - fnr_all).abs().sum()),
            "subgroup_auc_min": r["subgroup_auc"].min(), "subgroup_auc_spread": r["subgroup_auc"].max() - r["subgroup_auc"].min(),
            "subgroup_auc_pmean": power_mean(r["subgroup_auc"].tolist()),
            "bpsn_auc_pmean": power_mean(r["bpsn_auc"].tolist()), "bnsp_auc_pmean": power_mean(r["bnsp_auc"].tolist())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hatecheck-dir", default="resources/hatecheck")
    ap.add_argument("--hate-model", default="results/models/xlmr_hate_v5ens", help="Stage-3 model or ensemble folder.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/classification_fairness/hatecheck_by_target.csv")
    args = ap.parse_args()

    ours_thr = hate_thresholds(args.hate_model)
    rows, sums = [], []
    for lang in FILES:
        d = load_hatecheck(args.hatecheck_dir, lang)
        d = d[d["target_ident"].notna()].reset_index(drop=True)
        models = ([(OURS.format(Path(args.hate_model).name), args.hate_model, "hatespeech", ours_thr[lang])]
                  + [(*m, None) for m in PUBLISHED[lang]])
        for label, path, pos, thr in models:
            p, default = published_scores(d["test_case"].astype(str).tolist(), path, pos, args.batch_size)
            flag = p >= thr if thr is not None else default
            t = pd.DataFrame(per_group(d, p, flag))
            t.insert(0, "model", label)
            t.insert(0, "language", lang)
            rows.append(t)
            sums.append({"language": lang, "model": label,
                         "operating_point": f"threshold {thr:.4f}" if thr is not None else "model default",
                         **summary(t, d, flag)})
            print(f"{lang} {label}: done")
    t = pd.concat(rows, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    s = pd.DataFrame(sums)
    s.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    main_rows = t[t["reportable"]]
    for lang in FILES:
        x = main_rows[main_rows["language"] == lang]
        print(f"\n=== {lang}: TPR / subgroup AUC per group ===")
        print(x.pivot(index="group", columns="model", values="tpr").round(3).to_string())
        print(x.pivot(index="group", columns="model", values="subgroup_auc").round(3).to_string())
    print("\n" + s.round(3).to_string(index=False))
    print(f"\n-> {args.out}, _summary.csv")


if __name__ == "__main__":
    main()

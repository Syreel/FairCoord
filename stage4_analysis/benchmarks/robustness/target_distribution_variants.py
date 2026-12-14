"""Rerun target_distribution without posts naming several groups, and without control accounts inside communities.
Usage: python stage4_analysis/benchmarks/robustness/target_distribution_variants.py
       (results/stage4_analysis/benchmarks/single_group_distribution{,_summary}.csv,
        control_in_communities{,_profiles}.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method/fairness"))
from common import drop_low_coverage, explode_groups, load  # noqa: E402
from target_distribution import target_distribution_by_side  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402


def shares(hits: pd.DataFrame, groups: list[str]) -> pd.Series:
    """Compute the share of attacks on each group, a post naming two groups counted once per group.

    :param hits: [pd.DataFrame] Hateful posts.
    :param groups: [list] Groups.
    :return: [pd.Series] Share of each group.
    """
    c = explode_groups(hits)["g"].value_counts().reindex(groups, fill_value=0)
    return c / max(c.sum(), 1)


def changes(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Compare two runs of target_distribution on the groups they share.

    :param a: [pd.DataFrame] Reference run, indexed by target.
    :param b: [pd.DataFrame] Variant run, indexed by target.
    :return: [dict] Largest change of the difference (pp), sign flips, significant groups lost and gained.
    """
    common = a.index.intersection(b.index)
    return {"max_abs_change_pp": float((a.loc[common, "diff_pp"] - b.loc[common, "diff_pp"]).abs().max()),
            "sign_flips": int((np.sign(a.loc[common, "diff_pp"]) != np.sign(b.loc[common, "diff_pp"])).sum()),
            "significant_lost": int(((a.loc[common, "q_fdr"] < 0.05) & (b.loc[common, "q_fdr"] >= 0.05)).sum()),
            "significant_gained": int(((a.loc[common, "q_fdr"] >= 0.05) & (b.loc[common, "q_fdr"] < 0.05)).sum())}


def single_group_rows(corpus: str, subset: str, part: pd.DataFrame, k: pd.Series, t: pd.DataFrame,
                      g: dict) -> dict:
    """Summarise one run of the single-group check.

    :param corpus: [str] Operation.
    :param subset: [str] all posts or one group only.
    :param part: [pd.DataFrame] Posts of the run.
    :param k: [pd.Series] Number of groups each post names.
    :param t: [pd.DataFrame] Per-group result of target_distribution.
    :param g: [dict] Global result of target_distribution.
    :return: [dict] Summary row.
    """
    many = part["hit"] & (k[part.index] > 1)
    return {"corpus": corpus, "subset": subset, "hateful_posts": int(part["hit"].sum()),
            "hateful_2plus_groups": int(many.sum()),
            "share_2plus_coordinated": many[~part["isControl"]].sum() / max(part.loc[~part["isControl"], "hit"].sum(), 1),
            "share_2plus_control": many[part["isControl"]].sum() / max(part.loc[part["isControl"], "hit"].sum(), 1),
            "tv_pp": g["total_variation_pp"], "tv_p": g["p"],
            "groups_q05": int((t["q_fdr"] < 0.05).sum()), "groups": len(t)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--min-accounts", type=int, default=10)
    ap.add_argument("--min-control-hits", type=int, default=20,
                    help="Hateful posts the control members need before their target shares are compared.")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/stage4_analysis/benchmarks")
    args = ap.parse_args()

    def run(part: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        # Every run draws the same permutations, so the variants are compared with the run on all posts.
        return target_distribution_by_side(part, args.n_perm, np.random.default_rng(args.seed))

    single_rows, single_summary, control_summary, profiles = [], [], [], []
    for corpus in args.corpora:
        d = load(f"{args.hate_dir}/{corpus}_full.csv")
        d = drop_low_coverage(d, f"datasets/{corpus}_full_posts.csv", 50.0, label=f"{corpus}: ")
        t_all, g_all = run(d)

        # A hateful post naming two groups is counted against both, though it may attack one.
        k = d["groups"].str.count(r"\|") + 1
        t_one, g_one = run(d[k == 1])
        for subset, part, t, g in (("all posts", d, t_all, g_all), ("one group only", d[k == 1], t_one, g_one)):
            single_rows.append(t.assign(subset=subset, corpus=corpus)[["corpus", "subset", *t.columns]])
            single_summary.append(single_group_rows(corpus, subset, part, k, t, g))
        c = changes(t_all.set_index("target"), t_one.set_index("target"))
        single_summary[-1].update({"sign_flips_vs_all": c["sign_flips"], "significant_lost_vs_all": c["significant_lost"]})
        print(f"{corpus}: one group only, TV {g_all['total_variation_pp']:.1f} -> {g_one['total_variation_pp']:.1f} pp, "
              f"sign flips {c['sign_flips']}, significant groups lost {c['significant_lost']}")

        # Control accounts CoordGalaxy places in an analysed community (at least min_accounts coordinated accounts,
        # counted on the posts file) stay on the control side: does dropping them change the result?
        tl = pd.read_csv(f"datasets/{corpus}_full_posts.csv", usecols=["user", "community", "isControl"])
        tl = tl[~tl["isControl"].astype(str).str.lower().eq("true")].dropna(subset=["community"])
        size = tl.groupby("community")["user"].nunique()
        analysed = set(size[size >= args.min_accounts].index)
        inside = d["isControl"] & d["community"].isin(analysed)
        t_out, g_out = run(d[~inside])
        control_summary.append({
            "corpus": corpus,
            "control_accounts_inside": d.loc[inside, "user"].nunique(),
            "control_hateful_inside": int((inside & d["hit"]).sum()),
            "control_hateful": int((d["isControl"] & d["hit"]).sum()),
            "tv_as_used": g_all["total_variation_pp"],
            "tv_without": g_out["total_variation_pp"],
            **changes(t_all.set_index("target"), t_out.set_index("target")),
        })
        s = control_summary[-1]
        print(f"{corpus}: without control in communities, TV {s['tv_as_used']:.1f} -> {s['tv_without']:.1f} pp, "
              f"max change {s['max_abs_change_pp']:.1f} pp, flips {s['sign_flips']}, lost {s['significant_lost']}, "
              f"gained {s['significant_gained']}")

        # Mixed communities: do their control members attack like the coordinated members or like the rest of the
        # control?
        groups = sorted(explode_groups(d[d["hit"]])["g"].unique())
        rest = shares(d[d["isControl"] & ~inside & d["hit"]], groups)
        for comm in sorted(analysed):
            m = d[d["community"] == comm]
            co, ct = m[~m["isControl"]], m[m["isControl"]]
            if ct.empty:
                continue
            sc, st = shares(co[co["hit"]], groups), shares(ct[ct["hit"]], groups)
            # Target shares on fewer than min_control_hits hateful posts are not compared.
            enough = int(ct["hit"].sum()) >= args.min_control_hits
            profiles.append({
                "corpus": corpus, "community": f"c{int(comm)}",
                "coord_accounts": co["user"].nunique(), "ctrl_accounts": ct["user"].nunique(),
                "coord_hate_rate": co["hit"].mean(), "ctrl_hate_rate": ct["hit"].mean(),
                "coord_hateful": int(co["hit"].sum()), "ctrl_hateful": int(ct["hit"].sum()),
                "tv_ctrl_vs_coord_pp": 50 * (st - sc).abs().sum() if enough else np.nan,
                "tv_ctrl_vs_rest_of_control_pp": 50 * (st - rest).abs().sum() if enough else np.nan,
            })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(single_rows, ignore_index=True).to_csv(out / "single_group_distribution.csv", index=False)
    pd.DataFrame(single_summary).to_csv(out / "single_group_distribution_summary.csv", index=False)
    pd.DataFrame(control_summary).to_csv(out / "control_in_communities.csv", index=False)
    pd.DataFrame(profiles).to_csv(out / "control_in_communities_profiles.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + pd.DataFrame(single_summary).round(3).to_string(index=False))
    print("\n" + pd.DataFrame(control_summary).round(2).to_string(index=False))
    print("\n" + pd.DataFrame(profiles).round(3).to_string(index=False) + f"\n-> {out}")


if __name__ == "__main__":
    main()

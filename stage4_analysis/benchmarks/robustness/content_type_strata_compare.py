"""Check which significant coordinated/control differences keep sign and significance inside each content type.
Usage: python stage4_analysis/benchmarks/robustness/content_type_strata_compare.py
"""
from __future__ import annotations

import pandas as pd

FULL = "results/stage4_analysis/fairness/csv"
STRATA = "results/stage4_analysis/benchmarks/content_type_strata"
OUT = "results/stage4_analysis/benchmarks/content_type_strata.csv"
OPS = ["venezuela1", "ecuador", "uae", "iran1"]


def read(path: str) -> pd.DataFrame | None:
    """Read a csv, None if it is missing or empty.

    :param path: [str] Path.
    :return: [pd.DataFrame | None] Table.
    """
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):   # an empty stratum writes an empty file
        return None


def verdict(full: float, strat: float, significant: bool) -> str:
    """Judge a stratum against the full file: same sign and significant holds, same sign only is ns, opposite sign
    is a flip.

    :param full: [float] Difference on the full file.
    :param strat: [float] Difference inside the stratum.
    :param significant: [bool] Whether the stratum's difference is significant.
    :return: [str] Verdict.
    """
    if abs(strat) < 5e-4 or (strat > 0) != (full > 0):
        return "flip" if significant and abs(strat) >= 5e-4 else "flip or zero, ns"
    return "holds" if significant else "ns"


def main() -> None:
    """Compare every significant full-file difference with its content-type strata (from content_type_strata.sh)
    and write one row per analysis, cell and stratum."""
    rows = []
    for op in OPS:
        full = read(f"{FULL}/{op}_full_target_distribution.csv").set_index("target")
        for st in ("own", "retweet"):
            s = read(f"{STRATA}/{st}/csv/{op}_full_target_distribution.csv").set_index("target")
            for t, r in full[full.q_fdr < 0.05].iterrows():
                rows.append({"analysis": "target_distribution", "operation": op, "cell": t, "stratum": st,
                             "full": r.diff_pp, "stratum_value": s.loc[t, "diff_pp"], "stratum_q": s.loc[t, "q_fdr"],
                             "hateful_coordinated": s.coordinated_n.sum(), "hateful_control": s.control_n.sum(),
                             "verdict": verdict(r.diff_pp, s.loc[t, "diff_pp"], s.loc[t, "q_fdr"] < 0.05)})
        full = read(f"{FULL}/{op}_full_volume_bands.csv").set_index("band")
        for st in ("own", "retweet"):
            s = read(f"{STRATA}/{st}/csv/{op}_full_volume_bands.csv").set_index("band")
            for b, r in full[full.comparable & (full.p < 0.05)].iterrows():
                ok = b in s.index and bool(s.loc[b, "comparable"])
                rows.append({"analysis": "volume_bands", "operation": op, "cell": b, "stratum": st, "full": r.gap_pp,
                             "stratum_value": s.loc[b, "gap_pp"] if ok else None, "stratum_q": s.loc[b, "p"] if ok else None,
                             "verdict": verdict(r.gap_pp, s.loc[b, "gap_pp"], s.loc[b, "p"] < 0.05) if ok
                             else "not comparable"})
        full = read(f"{FULL}/{op}_full_concentration_vs_control.csv").set_index("community")
        for st in ("own", "retweet"):
            s = read(f"{STRATA}/{st}/csv/{op}_full_concentration_vs_control.csv")
            s = s.set_index("community") if s is not None else pd.DataFrame()
            for c, r in full[(full.q < 0.05) | (full.q_less < 0.05)].iterrows():
                ok = c in s.index and s.loc[c, "status"] == "tested"
                q = (s.loc[c, "q"] if r["diff"] > 0 else s.loc[c, "q_less"]) if ok else None   # the tail tested on the full file
                rows.append({"analysis": "concentration_vs_control", "operation": op, "cell": c, "stratum": st,
                             "full": r["diff"], "stratum_value": s.loc[c, "diff"] if ok else None, "stratum_q": q,
                             "verdict": verdict(r["diff"], s.loc[c, "diff"], q < 0.05) if ok else "not tested"})

    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False)
    print(t.groupby(["analysis", "stratum", "verdict"]).size().to_string())
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()

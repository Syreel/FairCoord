"""Test the concentration over the days of each community's attacks on a group, against its null and matched controls.
Usage: python stage4_analysis/method/serial_behaviour/time_concentration.py   (serial_behaviour/csv/all_full_time_concentration.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
from sync_vs_control import ci_time  # noqa: E402
from common import benjamini_hochberg, drop_low_coverage, explode_groups, load, test_rng  # noqa: E402
from target_spikes import windows  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402


def cells(d: pd.DataFrame, min_accounts=10, min_hits=20) -> list[dict]:
    """List the cells of target_spikes.spikes: the calendar is the days on which the community posted anything.

    :param d: [pd.DataFrame] Posts of common.load with their day (target_spikes.windows).
    :param min_accounts: [int] Accounts a community needs.
    :param min_hits: [int] Attacks a cell needs.
    :return: [list] One dict per cell: attacks per day, null day probabilities, first and last day.
    """
    co = d[~d["isControl"]].dropna(subset=["community"])
    size = co.groupby("community")["user"].nunique()
    co = co[co["community"].isin(size[size >= min_accounts].index)]
    hits = explode_groups(co[co["hit"]])
    out = []
    for comm, act in co.groupby("community"):
        base = act.groupby("w").size()
        base = base[base > 0]
        if len(base) < 3:
            continue
        p = (base / base.sum()).to_numpy()
        for g, gh in hits[hits["community"] == comm].groupby("g"):
            k = gh.groupby("w").size().reindex(base.index, fill_value=0).to_numpy()
            if k.sum() >= min_hits:
                out.append({"community": comm, "target": g, "k": k, "p": p,
                            "first_day": str(base.index.min()), "last_day": str(base.index.max())})
    return out


def test_ci(k: np.ndarray, p: np.ndarray, n_null: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Test the concentration index of a cell against the same attacks spread over the days in proportion to the
    community's activity.

    :param k: [np.ndarray] Attacks per day.
    :param p: [np.ndarray] Null probability of each day.
    :param n_null: [int] Null draws.
    :param rng: [np.random.Generator] Generator of this test.
    :return: [tuple] Observed index, null mean and one-sided p (share of the null at or above the observation).
    """
    n, days = int(k.sum()), len(k)
    obs = float(ci_time(k, days))
    null = np.empty(n_null)
    for s in range(0, n_null, 1000):          # in blocks: a draw is n_null x days
        draw = rng.multinomial(n, p, size=min(1000, n_null - s))
        null[s:s + len(draw)] = ci_time(draw, days)
    return obs, float(null.mean()), float((null >= obs).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--csv-dir", default="results/stage4_analysis/serial_behaviour/csv")
    ap.add_argument("--n-null", type=int, default=5000, help="As target_spikes.py.")
    ap.add_argument("--n-synthetic", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ops", nargs="+", default=list(OPERATIONS))
    args = ap.parse_args()
    csv_dir = Path(args.csv_dir)
    rng = test_rng(args.seed, "time_concentration")
    rows, ctrl, pool_cells = [], [], []
    for op in args.ops:
        inp = f"{args.hate_dir}/{op}_full.csv"
        print(f"=== {op} ===", flush=True)
        d = drop_low_coverage(load(inp), f"datasets/{op}_full_posts.csv", 50.0)
        n_spikes = len(pd.read_csv(csv_dir / f"{op}_full_spikes.csv"))
        for c in cells(windows(d, "D")):
            ci, ci_null, p_ci = test_ci(c["k"], c["p"], args.n_null, rng)
            rows.append({"operation": op, "community": int(c["community"]), "group": c["target"],
                         "n_attacks": int(c["k"].sum()), "n_attack_days": int((c["k"] > 0).sum()),
                         "D": len(c["k"]), "calendar": "days on which the community posted anything",
                         "calendar_first_day": c["first_day"], "calendar_last_day": c["last_day"],
                         "CI_time": ci, "CI_time_null_mean": ci_null, "p_CI": p_ci})
            pool_cells.append((c["k"].sum(), c["p"]))
        t = pd.DataFrame([r for r in rows if r["operation"] == op])
        assert len(t) == n_spikes, f"{op}: {len(t)} cells against {n_spikes} in the spikes csv"
        idx = [i for i, r in enumerate(rows) if r["operation"] == op]
        for i, q in zip(idx, benjamini_hochberg(t["p_CI"].to_numpy())):
            rows[i]["q_CI"] = q
        print(f"    {len(t)} cells; concentrated q<0.05: "
              f"{int((np.array([rows[i]['q_CI'] for i in idx]) < 0.05).sum())}", flush=True)
        v = pd.read_csv(csv_dir / f"{op}_full_sync_vs_control.csv", float_precision="round_trip")
        ctrl.append(v.rename(columns={"days": "control_days"}).assign(operation=op))

    t = pd.DataFrame(rows)
    v = pd.concat(ctrl, ignore_index=True)
    v["group"] = v["target"]
    t = t.merge(v[["operation", "community", "group", "status", "control_days", "ci_matched_coordinated",
                   "ci_matched_control", "diff_ci", "p_ci", "q_ci", "q_sync"]],
                on=["operation", "community", "group"], how="left")
    t["testable_vs_control"] = t["status"].eq("tested")
    t = t.rename(columns={"ci_matched_control": "CI_time_matched_control",
                          "ci_matched_coordinated": "CI_time_matched_coordinated",
                          "diff_ci": "z_diff_vs_control", "p_ci": "p_vs_control", "q_ci": "q_vs_control",
                          "q_sync": "q_sync_vs_control",
                          "control_days": "D_vs_control"})
    cols = ["operation", "community", "group", "n_attacks", "n_attack_days", "D", "CI_time", "CI_time_null_mean",
            "p_CI", "q_CI", "testable_vs_control", "CI_time_matched_control",
            "p_vs_control", "q_vs_control", "CI_time_matched_coordinated", "z_diff_vs_control",
            "q_sync_vs_control", "D_vs_control", "calendar", "calendar_first_day",
            "calendar_last_day"]
    out = csv_dir / "all_full_time_concentration.csv"
    t[cols].to_csv(out, index=False)

    rep = [f"Cells: {len(t)}. Concentrated (q<0.05): {int((t['q_CI'] < 0.05).sum())}."]
    for op, g in t.groupby("operation", sort=False):
        rep.append(f"  {op}: {int((g['q_CI'] < 0.05).sum())} of {len(g)}; median CI observed "
                   f"{g['CI_time'].median():.3f}, null {g['CI_time_null_mean'].median():.3f}; "
                   f"median D {int(g['D'].median())} days")
    tv = t[t["testable_vs_control"]]
    both = (tv["q_sync_vs_control"] < 0.05) & (tv["q_vs_control"] < 0.05)
    rep.append(f"Testable against the matched control: {len(tv)}. More concentrated than the control (q<0.05): "
               f"{int((tv['q_vs_control'] < 0.05).sum())}. Both more synchronous and more concentrated: "
               f"{int(both.sum())}.")
    for op, g in tv.groupby("operation", sort=False):
        b = (g["q_sync_vs_control"] < 0.05) & (g["q_vs_control"] < 0.05)
        rep.append(f"  {op}: {len(g)} testable; concentrated vs control {int((g['q_vs_control'] < 0.05).sum())}; "
                   f"both {int(b.sum())}")

    # Calibration: synthetic cells drawn from the null itself, with the N and the activity of real cells.
    print("calibration on synthetic cells", flush=True)
    rej = []
    rng_calibration = test_rng(args.seed, "calibration")
    for _ in range(args.n_synthetic):
        n, p = pool_cells[rng_calibration.integers(len(pool_cells))]
        k = rng_calibration.multinomial(int(n), p)
        rej.append(test_ci(k, p, args.n_null, rng_calibration)[2] < 0.05)
    rate = float(np.mean(rej))
    lo, hi = rate - 1.96 * np.sqrt(rate * (1 - rate) / len(rej)), rate + 1.96 * np.sqrt(rate * (1 - rate) / len(rej))
    rep.append(f"Calibration: {len(rej)} synthetic cells from the null (N and activity of real cells), rejected at "
               f"p<0.05: {rate:.3f} (95% interval {max(lo, 0):.3f}-{hi:.3f})")
    rep.append("Calendar of the main test: the days on which the community posted anything (as target_spikes), "
               "not every calendar day; against the matched control: every day from the community's first to last "
               "attack on the group (as sync_vs_control).")
    text = "\n".join(rep)
    print("\n" + text, flush=True)
    (csv_dir / "all_full_time_concentration_report.txt").write_text(text + "\n")
    print(f"\n-> {out}", flush=True)


if __name__ == "__main__":
    main()

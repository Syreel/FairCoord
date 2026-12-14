"""Check that concentration_vs_control.py rejects about 5% of the time on placebos of matched control accounts.
Usage: python stage4_analysis/benchmarks/synthetic_and_placebo/concentration_vs_control_check.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage1_coordination/method"))
from config import OPERATIONS  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[3] / "stage4_analysis" / "method" / "fairness" / "concentration_vs_control.py"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    ap.add_argument("--corpora", nargs="+", default=list(OPERATIONS))
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default="results/stage4_analysis/benchmarks/concentration_vs_control_placebo.csv")
    args = ap.parse_args()

    # Control accounts matched to each community take its place and are tested against the rest of the control,
    # with many seeds; the share of p < 0.05 should stay near 5% in each direction.
    with tempfile.TemporaryDirectory() as tmp:
        def run(job: tuple[str, int]) -> None:
            """Run the placebo test on one corpus with one seed."""
            c, s = job
            subprocess.run([sys.executable, str(SCRIPT), "--input", f"{args.hate_dir}/{c}_full.csv",
                            "--out-prefix", f"{tmp}/s{s}/{c}_full", "--placebo", "--seed", str(s),
                            "--n-perm", str(args.n_perm)], check=True, capture_output=True)
        with ThreadPoolExecutor(args.jobs) as ex:
            list(ex.map(run, [(c, s) for c in args.corpora for s in range(1, args.seeds + 1)]))
        frames = []
        for c in args.corpora:
            for s in range(1, args.seeds + 1):
                t = pd.read_csv(f"{tmp}/s{s}/fairness/csv/{c}_full_concentration_vs_control_placebo.csv")
                frames.append(t[t["status"].eq("tested")].assign(corpus=c, seed=s))
    t = pd.concat(frames)
    rows = []
    for name, g in [("all", t)] + list(t.groupby("corpus")):
        rows.append({"corpus": name, "tests": len(g),
                     "rejected_more_p05": (g["p"] < .05).mean(), "rejected_less_p05": (g["p_less"] < .05).mean(),
                     "rejected_maximin_p05": (g["p_maximin"] < .05).mean(),
                     "rejected_more_q05": (g["q"] < .05).mean(), "rejected_less_q05": (g["q_less"] < .05).mean()})
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(3).to_string(index=False) + f"\n-> {args.out}")


if __name__ == "__main__":
    main()

"""Compare the hate rate of coordinated and control accounts inside bands of similar posting volume.
Usage:
    python stage4_analysis/method/fairness/volume_bands.py --input results/stage3_hate/venezuela1_full.csv --out-prefix results/stage4_analysis/venezuela1_full
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "plotting"))
# Imported first: it selects the non-interactive backend and installs the shared rcParams.
import figure_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from common import load, test_rng, two_sided_p  # noqa: E402

# Band edges in selected posts per account, right-inclusive: (2, 10] is "3-10", and so on.
BINS = [2, 10, 30, 100, 300, 10 ** 7]
LABELS = ["3-10", "11-30", "31-100", "101-300", "300+"]


def per_account(d: pd.DataFrame, min_posts: int) -> pd.DataFrame:
    """Count each account's selected and hateful posts and assign its volume band.

    Accounts under `min_posts` selected posts are dropped: with one or two posts the account's
    rate is 0% or 100% and says nothing about its behaviour.

    :param d: [pd.DataFrame] Posts of common.load.
    :param min_posts: [int] Selected posts an account needs.
    :return: [pd.DataFrame] One row per account: side, post, hate and band.
    """
    pu = d.groupby(["user", "isControl"]).agg(post=("hit", "size"),
                                              hate=("hit", "sum")).reset_index()
    pu = pu[pu["post"] >= min_posts].copy()
    pu["band"] = pd.cut(pu["post"], BINS, labels=LABELS)
    return pu


def banded(pu: pd.DataFrame, n_perm: int, n_boot: int, min_side: int, seed: int) -> pd.DataFrame:
    """Compare, per band, the pooled hate rate of the two sides: the gap, its permutation p and bootstrap interval.
    The pooled comparison is not interpretable, because the hate rate falls as volume rises and the most prolific
    accounts have no control counterpart.

    The permutation shuffles `isControl` among the accounts *of that band only*, so the null
    holds volume fixed; the bootstrap resamples accounts, never posts, because posts are
    nested inside accounts.

    :param pu: [pd.DataFrame] Accounts of per_account.
    :param n_perm: [int] Permutations.
    :param n_boot: [int] Bootstrap replicates.
    :param min_side: [int] Accounts each side needs in a band.
    :param seed: [int] Base seed; the permutation and the bootstrap derive their own generators.
    :return: [pd.DataFrame] One row per band.
    """
    rng_perm, rng_boot = test_rng(seed, "band_permutation"), test_rng(seed, "band_bootstrap")
    rows = []
    for b, g in pu.groupby("band", observed=True):
        co, ct = g[~g["isControl"]], g[g["isControl"]]
        r = {"band": str(b), "n_co": len(co), "n_ct": len(ct),
             "posts_co": int(co["post"].sum()), "posts_ct": int(ct["post"].sum()),
             "share_coordinated": len(co) / len(g) * 100 if len(g) else np.nan,
             "rate_co": co["hate"].sum() / co["post"].sum() * 100 if len(co) else np.nan,
             "rate_ct": ct["hate"].sum() / ct["post"].sum() * 100 if len(ct) else np.nan}
        if len(co) < min_side or len(ct) < min_side:
            r |= {"gap_pp": np.nan, "p": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                  "comparable": False}
            rows.append(r)
            continue
        n, k = g["post"].to_numpy(), g["hate"].to_numpy()
        ctrl = g["isControl"].to_numpy().astype(bool)

        def gap(mask: np.ndarray) -> float:
            """Gap (pp) between the coordinated and the control rate for one assignment of the sides."""
            # Pooled rate of the coordinated accounts (mask False) minus the control's, in pp:
            # posts are pooled inside each side, so prolific accounts weigh more.
            return (k[~mask].sum() / n[~mask].sum() - k[mask].sum() / n[mask].sum()) * 100

        obs = gap(ctrl)
        null = np.empty(n_perm)
        perm = ctrl.copy()
        for i in range(n_perm):
            rng_perm.shuffle(perm)
            null[i] = gap(perm)
        # Bootstrap each side separately, then difference the replicate rates.
        reps = {}
        for lab, sub in (("co", co), ("ct", ct)):
            nn, kk = sub["post"].to_numpy(), sub["hate"].to_numpy()
            idx = rng_boot.integers(0, len(sub), size=(n_boot, len(sub)))
            reps[lab] = kk[idx].sum(axis=1) / nn[idx].sum(axis=1) * 100
        diff = reps["co"] - reps["ct"]
        r |= {"gap_pp": obs, "p": two_sided_p(obs, null),
              "ci_lo": float(np.percentile(diff, 2.5)),
              "ci_hi": float(np.percentile(diff, 97.5)), "comparable": True}
        rows.append(r)
    return pd.DataFrame(rows)


def plot(t: pd.DataFrame, name: str, path: str) -> None:
    """Draw two panels sharing the band axis: the two sides' hate rates (shaded where a band is not comparable, gap
    annotated where p<0.05), and how coordinated each band's accounts are.

    :param t: [pd.DataFrame] Output of banded.
    :param name: [str] Corpus.
    :param path: [str] Output file.
    """
    fig, axes = plt.subplots(2, 1, figsize=fs.figsize(7.4, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.4]})
    x = np.arange(len(t))
    for col, colour, lab in (("rate_co", fs.COORDINATED, "coordinated"),
                             ("rate_ct", fs.CONTROL, "control")):
        m = t[col].notna()
        axes[0].plot(x[m], t.loc[m, col], marker="o", ms=fs.lw(7), lw=fs.lw(2), color=colour, label=lab)
    for i, r in t.iterrows():
        if not r["comparable"]:
            axes[0].axvspan(i - 0.5, i + 0.5, color="#F2F2F2", zorder=0)
        elif r["p"] < 0.05:
            hi = max(r["rate_co"], r["rate_ct"])
            # The size of the gap, always with "+", above the side that is higher.
            axes[0].annotate(f"+{abs(r['gap_pp']):.1f} pp", (i, hi), textcoords="offset points",
                             xytext=(0, fs.lw(11)), ha="center", fontsize=fs.SMALL, color="black")
    axes[0].set_ylabel("Hate rate (%)")
    axes[0].legend()
    axes[0].grid(axis="y")
    axes[1].bar(x, t["share_coordinated"], color=fs.COORDINATED, alpha=0.75)
    axes[1].set_ylim(0, 118)
    axes[1].set_ylabel("Coordinated\naccounts (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(t["band"])
    axes[1].set_xlabel("Selected posts per account")
    for i, r in t.iterrows():
        axes[1].text(i, r["share_coordinated"] + 3,
                     f"{int(r['n_co'])}/{int(r['n_co'] + r['n_ct'])}", ha="center",
                     fontsize=fs.TINY, color=fs.MUTED)
    fig.tight_layout()
    fs.save(fig, path,
            title=f"{fs.corpus_label(name)} — hate rate of the two sides at equal posting volume",
            note="Upper panel: hate rate of each side inside a band of selected posts per "
                 "account, annotated where the permutation test gives p < 0.05 with the gap in "
                 "percentage points, above the side that is higher. Grey bands hold fewer than ten accounts on one of the "
                 "two sides and are not compared. Lower panel: the share of that band's "
                 "accounts that are coordinated, with the two counts. The pooled comparison "
                 "over all bands is not interpretable, because above 100 posts most corpora "
                 "hold no control account at all.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Stage-3 output of the corpus.")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--min-posts", type=int, default=3)
    ap.add_argument("--min-side", type=int, default=10,
                    help="Accounts each side needs in a band for it to be compared.")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from-csv", action="store_true",
                    help="Redraw the figure from the saved <corpus>_volume_bands.csv, without the tests.")
    args = ap.parse_args()

    base = Path(args.out_prefix)
    # Outputs go to fairness/; --out-prefix names only the corpus.
    csv_dir = base.parent / "fairness" / "csv"
    plot_dir = base.parent / "fairness" / "plots"
    for _d in (csv_dir, plot_dir, base.parent / "log"):
        _d.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        name = Path(args.input).stem
        plot(pd.read_csv(csv_dir / f"{name}_volume_bands.csv"), name, str(plot_dir / f"{name}_volume_bands.png"))
        return
    d = load(args.input)
    pu = per_account(d, args.min_posts)
    t = banded(pu, args.n_perm, args.n_boot, args.min_side, args.seed)
    name = Path(args.input).stem
    print(f"=== {name} | hate rate by posting volume ===")
    print(f"    {len(pu):,} accounts with >= {args.min_posts} selected posts\n")
    print(t.round(3).to_string(index=False))

    ok = t[t["comparable"]]
    pooled_co = pu.loc[~pu["isControl"], "hate"].sum() / pu.loc[~pu["isControl"], "post"].sum() * 100
    pooled_ct = pu.loc[pu["isControl"], "hate"].sum() / pu.loc[pu["isControl"], "post"].sum() * 100
    print(f"\n    pooled over all bands: coordinated {pooled_co:.2f}%, control {pooled_ct:.2f}%, "
          f"gap {pooled_co - pooled_ct:+.2f} pp")
    if len(ok):
        share = ok["posts_co"].sum() / pu.loc[~pu["isControl"], "post"].sum() * 100
        print(f"    but only {len(ok)} of {len(t)} bands are comparable, holding "
              f"{share:.1f}% of the coordinated posts")
        signs = set(np.sign(ok["gap_pp"].dropna()))
        if len(signs) > 1:
            print("    WARNING: comparable bands disagree in sign with each other")
        if len(signs) == 1 and np.sign(pooled_co - pooled_ct) not in signs:
            print("    WARNING: every comparable band disagrees in sign with the pooled gap")

    t.to_csv(csv_dir / f"{base.name}_volume_bands.csv", index=False)
    plot(t, name, str(plot_dir / f"{base.name}_volume_bands.png"))


if __name__ == "__main__":
    main()

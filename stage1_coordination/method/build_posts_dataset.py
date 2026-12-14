"""Write every post of an operation with its author's stage-1 community, the input of stage 2.
Usage: python stage1_coordination/method/build_posts_dataset.py --operation venezuela1   (datasets/<op>_full_posts.csv)
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from config import COORDGALAXY, OPERATIONS, PARTITION, ROOT

COLUMNS = ["id", "user", "community", "language", "text", "hashtag", "created", "isControl", "contentType"]


def find_multiplex_file(results_root: Path, operation: str, relative: str) -> str:
    """Find one file of the multiplex network under CoordGalaxy's results tree.

    :param results_root: [Path] Results folder of CoordGalaxy.
    :param operation: [str] Name of the operation.
    :param relative: [str] Path of the file inside the multiplex network folder.
    :return: [str] Path of the only matching file.
    """
    pattern = str(Path(results_root) / operation / "**" / "multi_co_action" / "*" / relative)
    matches = glob.glob(pattern, recursive=True)
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {relative} under {results_root}/{operation}, found {len(matches)}.")
    return matches[0]


def community_per_account(com_df: pd.DataFrame) -> pd.Series:
    """Assign each account one community: the one it has in most layers of the multiplex network.

    :param com_df: [pd.DataFrame] Communities written by CoordGalaxy, one row per account and layer.
    :return: [pd.Series] Community of each account, indexed by account.
    """
    if {"actor", "cid"}.issubset(com_df.columns):
        return com_df.groupby("actor")["cid"].agg(lambda s: s.value_counts().idxmax())
    if {"userId", "group"}.issubset(com_df.columns):   # algorithms run on the flattened network
        return com_df.set_index("userId")["group"]
    raise ValueError(f"Unrecognized com_df schema: columns={list(com_df.columns)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--operation", required=True, choices=OPERATIONS)
    ap.add_argument("--partition", default=PARTITION, help="Community-detection folder name.")
    ap.add_argument("--results-root", default=str(COORDGALAXY / "results"))
    ap.add_argument("--data-root", default=str(COORDGALAXY / "data"))
    ap.add_argument("--out", default=None, help="Default: datasets/<operation>_full_posts.csv.")
    args = ap.parse_args()
    op = args.operation
    data = Path(args.data_root) / op
    out = Path(args.out) if args.out else ROOT / "datasets" / f"{op}_full_posts.csv"

    com_df_path = find_multiplex_file(args.results_root, op, f"community/{args.partition}/user_dataframe/com_df.csv")
    df = pd.read_csv(data / "temp_data" / "normalized_tweets.csv")   # posts as normalized by CoordGalaxy
    df["community"] = df["userId"].map(community_per_account(pd.read_csv(com_df_path)))
    n = int(df["community"].notna().sum())
    print(f"Community source: {com_df_path}\nPosts with a community: {n:,} / {len(df):,} ({n / len(df):.1%}); "
          "the rest are kept, with community empty.")

    # The normalized file drops text and language: both come from the raw file, joined on the post id.
    raw = (pd.read_csv(data / "original" / f"{op}.csv", usecols=["postid", "post_language", "post_text"], dtype=str)
           .drop_duplicates(subset="postid", keep="first").set_index("postid"))
    df = df.join(raw, on="id")
    print(f"Posts with text: {int(df['post_text'].notna().sum()):,} / {len(df):,}")

    df = df.rename(columns={"userId": "user", "post_language": "language", "post_text": "text",
                            "hashtag_list": "hashtag"})[COLUMNS]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df):,} rows)")


if __name__ == "__main__":
    main()

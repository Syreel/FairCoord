"""Run CoordGalaxy (stage 1) on one operation with the configuration of config.py.
Usage: python stage1_coordination/method/run_coordgalaxy.py --operation venezuela1   (coordgalaxy/results/<operation>/)
"""
from __future__ import annotations

import argparse

from config import OPERATIONS, get_config, use_coordgalaxy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--operation", required=True, choices=OPERATIONS)
    args = ap.parse_args()
    op = args.operation
    use_coordgalaxy()
    import main_russia1 as pipeline  # the pipeline of CoordGalaxy for the Information Operations schema
    from InputManager.dataset import DATASET_PREPROCESSORS
    from InputManager.dataset.information_operation_preprocessing import InformationOperationPreprocessing

    # The four operations share the Twitter Information Operations schema, which CoordGalaxy reads with
    # this class; registering the name is all a dataset of that schema needs.
    DATASET_PREPROCESSORS[op] = InformationOperationPreprocessing
    # The pipeline reads its raw file under a fixed name; point it at this operation's.
    pipeline.RAW_TWEETS_FILE = f"{op}.csv"
    pipeline.run_pipeline(get_config(op))


if __name__ == "__main__":
    main()

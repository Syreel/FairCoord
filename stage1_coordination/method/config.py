"""Hold the stage-1 parameters: the CoordGalaxy configuration of the four operations."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COORDGALAXY = ROOT / "coordgalaxy"

OPERATIONS = ("venezuela1", "uae", "ecuador", "iran1")
CO_ACTIONS = ("co-retweet", "co-reply", "co-url-domain", "co-mention", "co-hashtag")
# Minimum number of shared actions for an edge to survive, per layer: hashtags are shared by chance far more often.
MIN_SHARED_ACTIONS = {"co-retweet": 2, "co-reply": 2, "co-url-domain": 2, "co-mention": 2, "co-hashtag": 7}
GLOUVAIN = {"omega": 0.1, "gamma": 1}
# The partition the later stages read, named as CoordGalaxy names its folder: glouvain_omega_0.1_gamma_1.
PARTITION = "glouvain_" + "_".join(f"{k}_{v}" for k, v in GLOUVAIN.items())

# Community detection on venezuela1, ecuador and iran1: glouvain and the alternatives the validation compares.
SINGLE_LAYER_ALL = {"louvain": [{"resolution": 1}], "infomap": [None]}
MULTIPLEX_ALL = {
    "ginfomap": [{"interlayer_weight": 0.15}],
    "flat_ec_infomap": [None],
    "flat_nw_infomap": [None],
    "flat_weighted_sum_infomap": [None],
    "glouvain": [GLOUVAIN],
    "flat_ec_louvain": [{"resolution": 1}],
    "flat_nw_louvain": [{"resolution": 1}],
    "flat_weighted_sum_louvain": [{"resolution": 1}],
}
# Community detection on uae: glouvain and single-layer Louvain only.
SINGLE_LAYER_UAE = {"louvain": SINGLE_LAYER_ALL["louvain"]}
MULTIPLEX_UAE = {"glouvain": MULTIPLEX_ALL["glouvain"]}


def use_coordgalaxy() -> None:
    """Make the packages of CoordGalaxy importable."""
    if str(COORDGALAXY) not in sys.path:
        sys.path.insert(0, str(COORDGALAXY))


def get_config(operation: str):
    """Build the CoordGalaxy configuration of one operation.

    :param operation: [str] Name of the operation.
    :return: [configs.base.PipelineConfig] Configuration of the CoordGalaxy pipeline.
    """
    use_coordgalaxy()
    from Objects.CoAction.CoAction import CoAction
    from Objects.Filter.Filter import Filter
    from Objects.TimeWindow.TimeWindow import TimeWindow
    from configs.base import PipelineConfig

    if operation not in OPERATIONS:
        raise ValueError(f"Unknown operation {operation!r}; expected one of {', '.join(OPERATIONS)}.")
    tw = TimeWindow(type_output_network="merged", type_time_window="OTW", tw_str="7d",
                    tw_slide_interval_str="6d", type_merge="average")
    action = {ca: Filter("merge_filter_action", MIN_SHARED_ACTIONS[ca], None) for ca in CO_ACTIONS}
    # Final filter: the shared-action minimum first, then the median edge weight of the survivors.
    final = {ca: Filter("median", None, Filter("merge_filter_action", MIN_SHARED_ACTIONS[ca], None))
             for ca in CO_ACTIONS}
    uae = operation == "uae"
    return PipelineConfig(
        dataset_name=operation,
        known_url=[],
        exclude_domain_list=[],
        exclude_hashtag_list=[],
        exclude_mention_dict={},
        filter_dataset={ca: False for ca in CO_ACTIONS},
        user_fraction=1.0,                 # every account enters the network
        type_filter="top_co_action_merge",
        user_selection_fractions=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1],
        tw=tw,
        co_action_list=list(CO_ACTIONS),
        similarity_function="tfidf_cosine_similarity",
        list_ca=[CoAction(ca, "tfidf_cosine_similarity") for ca in CO_ACTIONS],
        co_action_filters={"no_filter": {ca: None for ca in CO_ACTIONS}, "n_action": action, "final": final},
        metrics_to_compute=["connected_components", "weight_statistics", "nNodes", "nEdges", "directed",
                            "sizeLargestComponent", "density", "clusteringCoefficient", "averagePathLength",
                            "diameter"],
        metrics_node_to_compute=["degree_centrality", "eigenvector_centrality", "page_rank",
                                 "local_clustering_coefficient"],
        single_layer_algorithm_dict=SINGLE_LAYER_UAE if uae else SINGLE_LAYER_ALL,
        multiplex_algorithm_dict=MULTIPLEX_UAE if uae else MULTIPLEX_ALL,
        similarity_parallelize_window=70,
    )

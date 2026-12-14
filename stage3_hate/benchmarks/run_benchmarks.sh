#!/bin/bash
# Stage 3 benchmarks: cross-validation, thresholds and their stability, prevalence on HateDay, the ensemble and the
# comparison models on HateCheck, Davidson, Measuring Hate Speech and Borkan's metrics, the hate left out by stage 2.
# Usage: GPU=<id> PYTHON=<python of the analysis environment> bash stage3_hate/benchmarks/run_benchmarks.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
run () { nice -n 19 $P stage3_hate/"$@" > /dev/null; echo "$*: exit $?"; }
# CPU, from saved scores
run benchmarks/hateday/cross_validation_evaluate.py
run benchmarks/recipe_sweep_summary.py
run benchmarks/hateday/threshold_stability.py
run benchmarks/hateday/hateday_prevalence.py
# GPU
run benchmarks/hateday/calibrated_count_on_selected.py
run benchmarks/hateday/hateday_unselected_targets.py           # reads the selection written by the line above (CPU)
run benchmarks/external_benchmarks.py             # Davidson, Measuring Hate Speech, Borkan, HateCheck
run benchmarks/discarded_hate.py
run benchmarks/davidson_by_model.py               # published models and the HateXplain-only comparison model
# Discarded instrument (Detoxify), reported in the appendix; needs the detoxify package and Hugging Face models.
run discarded/borkan_bias_metrics.py

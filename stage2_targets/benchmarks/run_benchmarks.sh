#!/bin/bash
# Stage 2 benchmarks: the target models on HateXplain, Measuring Hate Speech, MLMA, the Spanish thematic corpora and
# SuperTweetEval, the English thresholds and the threshold sweep (GPU; its figures come from plotting/make_figures.sh).
# Usage: GPU=<id> PYTHON=<python of the analysis environment> bash stage2_targets/benchmarks/run_benchmarks.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
run () { nice -n 19 $P stage2_targets/benchmarks/"$@" > /dev/null; echo "$*: exit $?"; }
run evaluate_on_hatexplain.py
run evaluate_on_mhs.py
run compare_with_mlma.py
run mlma_black_people.py
run spanish_weak_labels.py
run supertweeteval_target.py --split validation test
run english_threshold_check.py
run threshold_sweep.py

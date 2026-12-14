#!/bin/bash
# Fairness of target detection, of hate detection and of the two chained, per protected group (GPU, then CPU).
# Usage: GPU=<id> PYTHON=<python of the analysis environment> bash classification_fairness/run_classification_fairness.sh
set -u
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
run () { nice -n 19 $P classification_fairness/"$@" > /dev/null; echo "$*: exit $?"; }
run chain_fairness.py                      # writes the per-post scores the next steps read
run target_detection_fairness.py
run hatecheck_fairness.py
run hatecheck_by_target.py
run fairness_matrix.py
run chain_fairness_published_models.py
run chain_sensitivity.py
run recall_corrected_distribution.py
run recall_corrected_distribution.py --benchmark "Measuring Hate Speech" --out results/classification_fairness/recall_corrected_distribution_mhs.csv

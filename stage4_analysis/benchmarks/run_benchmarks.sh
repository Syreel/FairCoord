#!/bin/bash
# Stage 4 benchmarks: the tests on synthetic and placebo data, the robustness of the results to stricter counts, to
# content type, to single-group posts and to the control accounts inside communities, and the word attributions.
# Usage: GPU=<id> PYTHON=<python of the analysis environment> bash stage4_analysis/benchmarks/run_benchmarks.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
B=stage4_analysis/benchmarks
run () { nice -n 19 $P $B/"$@" > /dev/null; echo "$*: exit $?"; }
# CPU
run synthetic_and_placebo/attack_regularity_synthetic.py
run synthetic_and_placebo/sync_vs_control_check.py synthetic
CORPORA=$(for C in venezuela1 uae ecuador iran1; do echo results/stage3_hate/${C}_full.csv; done)
run synthetic_and_placebo/sync_vs_control_check.py placebo --input $CORPORA
for C in venezuela1 uae ecuador iran1; do
  nice -n 19 $P stage4_analysis/method/systematic_behaviour/network_hate_contribution.py --synthetic --dataset $C \
    --pipeline-csv results/stage3_hate/${C}_full.csv > /dev/null
  echo "network_hate_contribution --synthetic $C: exit $?"
done
run synthetic_and_placebo/concentration_vs_control_check.py
run robustness/cell_robustness.py
run robustness/target_distribution_variants.py
run peak_days.py
PYTHON=$P bash $B/robustness/content_type_strata.sh > /dev/null; echo "content_type_strata: exit $?"
run robustness/content_type_strata_compare.py
# GPU
run explainability/validate_span_attribution.py
run explainability/span_model_choice.py
run explainability/span_gloss_mt_check.py

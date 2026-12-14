#!/bin/bash
# Shapley word attributions on every hate post of the four corpora (GPU), then the word lists.
# Usage: PYTHON=<python of the analysis environment> GPU=<index> bash stage4_analysis/method/run_hate_spans.sh
# Resumable: each chunk of posts is written when done and skipped on a rerun, so an interruption costs at most one
# chunk. Smallest corpus first, so partial results exist early.
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
HATE_DIR=${HATE_DIR:-results/stage3_hate}         # stage-3 output (ensemble) whose hate posts are explained
# One ensemble member explains them: Shapley on the ensemble costs five times as much, and this member
# agrees with the ensemble's attributions more than any two members agree with each other, in every
# language (stage4_analysis/benchmarks/explainability/span_model_choice.py, results/stage4_analysis/benchmarks/span_model_choice.csv).
MODEL=${SPAN_MODEL:-results/models/xlmr_hate_v5cv_fold1}
LOG=results/stage4_analysis/log/run_hate_spans.log
mkdir -p "$(dirname "$LOG")"
say () { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a $LOG; }

CORPORA="ecuador_full uae_full iran1_full venezuela1_full"
for C in $CORPORA; do
  say "$C: attribution"
  nice -n 19 $P stage4_analysis/method/explainability/hate_spans.py attribute --corpus $C --hate-dir $HATE_DIR --model-dir $MODEL >> $LOG 2>&1
  say "$C: attribution exit $?"
done

say "aggregate"
nice -n 19 $P stage4_analysis/method/explainability/hate_spans.py aggregate --corpora $CORPORA --hate-dir $HATE_DIR >> $LOG 2>&1
say "aggregate exit $?"
say "done"

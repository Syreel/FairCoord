#!/bin/bash
# Stage 3: the five cross-validation fold models, their scores on the four operations, then the ensemble (GPU);
# every step whose output exists is skipped.
# Usage: GPU=<id> PYTHON=<python of the analysis environment> bash stage3_hate/method/run_stage3.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
WORK=results/stage3_hate/ensemble              # per-fold held-out scores and corpus scores, logs
CORPORA="venezuela1 uae ecuador iran1"
RECIPE="--no-es-superset --epochs 6 --stop-epoch 3"
mkdir -p $WORK/log
LOG=$WORK/log/run_stage3.log
say () { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a $LOG; }
run () { nice -n 19 "$@"; }

# 1. The five fold models, weights kept; each scores the fold it never saw.
for F in 0 1 2 3 4; do
  M=results/models/xlmr_hate_v5cv_fold$F
  S=$WORK/fold$F/heldout_scores.parquet
  if [ -f $S ] && [ -f $M/model.safetensors ]; then say "fold $F: done, skipped"; continue; fi
  say "fold $F: training"
  run $P stage3_hate/method/finetune_xlmr_hate.py $RECIPE --cv-folds 5 --cv-fold $F \
    --heldout-out $S --out-dir $M >> $WORK/log/fold$F.log 2>&1
  say "fold $F: exit $?"
  [ -f $S ] && [ -f $M/model.safetensors ] || { say "fold $F: no scores or no weights, stopping"; exit 1; }
done

# 2. Every fold model on the corpora, on the same selected posts.
for F in 0 1 2 3 4; do
  for C in $CORPORA; do
    O=$WORK/fold$F/${C}_full.csv
    [ -f $O ] && { say "fold $F ${C}_full: done, skipped"; continue; }
    say "fold $F ${C}_full: scoring"
    run $P stage3_hate/method/run_hate_detection.py --corpus ${C}_full \
      --model-dir results/models/xlmr_hate_v5cv_fold$F --out-dir $WORK/fold$F \
      > $WORK/log/fold${F}_${C}_full.log 2>&1
    say "fold $F ${C}_full: exit $?"
  done
done
# 3. The ensemble: thresholds from the members' out-of-fold scores, one decision per post (CPU).
run $P stage3_hate/method/build_ensemble.py >> $LOG 2>&1
say "ensemble: exit $?"
say "done"

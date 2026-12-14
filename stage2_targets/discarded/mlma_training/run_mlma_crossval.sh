#!/bin/bash
# Stage-2 target model on MLMA in 5-fold cross-validation (folds of mlma_crossval.py prepare); scored folds are skipped.
# Usage: GPU=<id> PYTHON=<python> [FOLDS="0 1"] [VARIANT=posonly] \
#            bash stage2_targets/discarded/mlma_training/run_mlma_crossval.sh [fr|ar ...]
set -u
cd "$(dirname "$0")/../../.." || exit 1
P=${PYTHON:-python}
GPU=${GPU:-0}
WORK=results/stage2_targets/discarded/mlma_crossval
FOLDS=${FOLDS:-"0 1 2 3 4"}
LANGS=${*:-fr ar}
VARIANT=${VARIANT:-}
SUF=${VARIANT:+_$VARIANT}
FLAGS=""; [ "$VARIANT" = posonly ] && FLAGS="--extra-positive-only"
declare -A MHC=([fr]=french [ar]=arabic)
mkdir -p $WORK/log

for L in $LANGS; do
  for F in $FOLDS; do
    OUT=$WORK/$L/fold${F}_scores$SUF.csv
    [ -f "$OUT" ] && { echo "$L fold $F: done, skipped"; continue; }
    echo "[$(date +%H:%M:%S)] $L fold $F $VARIANT"
    CUDA_VISIBLE_DEVICES=$GPU nice -n 19 $P stage2_targets/method/finetune_xlmr_target.py \
      --dataset resources/hatexplain/dataset.json \
      --divisions resources/hatexplain/post_id_divisions.json \
      --model xlm-roberta-large --epochs 6 --batch-size 32 --lr 2e-5 --warmup-ratio 0.1 --seed 42 \
      --add-mhc ${MHC[$L]} \
      --extra-train-csv $WORK/$L/fold${F}_train.csv $FLAGS \
      --predict-csv $WORK/$L/fold${F}_test.csv --predict-out $OUT \
      --no-save-model --out-dir $WORK/$L/fold${F}_run$SUF \
      > $WORK/log/${L}_fold${F}$SUF.log 2>&1
    echo "[$(date +%H:%M:%S)] $L fold $F exit $?"
  done
done

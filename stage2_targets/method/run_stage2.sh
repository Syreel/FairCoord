#!/bin/bash
# Stage 2: the four target models, trained only when missing, then the model of each post's language on the four
# operations, one file per operation (GPU).
# Usage: GPU=<id> PYTHON=<python of the analysis environment> bash stage2_targets/method/run_stage2.sh [operation ...]
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=results/stage2_targets
mkdir -p $OUT/by_language $OUT/log
train () {
  local M=$1; shift
  [ -f results/models/$M/thresholds.json ] && return
  nice -n 19 $P stage2_targets/method/finetune_xlmr_target.py --dataset resources/hatexplain/dataset.json \
    --divisions resources/hatexplain/post_id_divisions.json --out-dir results/models/$M "$@" > $OUT/log/train_$M.log 2>&1
  echo "train $M: exit $?"
}
train xlmr_target
train xlmr_target_es --add-mhc spanish --declared-threshold 0.5
train xlmr_target_ar --add-mhc arabic --declared-threshold 0.5
train xlmr_target_fr --add-mhc french --declared-threshold 0.5
for C in ${*:-venezuela1 uae ecuador iran1}; do
  for L in en es ar fr; do
    nice -n 19 $P stage2_targets/method/run_target_detection.py --posts-csv datasets/${C}_full_posts.csv \
      --language $L --out $OUT/by_language/${C}_full_$L.csv > $OUT/log/${C}_full_$L.log 2>&1
    echo "$C $L: exit $?"
  done
  $P stage2_targets/method/merge_languages.py --out $OUT/${C}_full.csv $OUT/by_language/${C}_full_*.csv
done

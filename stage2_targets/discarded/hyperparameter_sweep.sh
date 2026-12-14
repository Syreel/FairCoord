#!/bin/bash
# Hyperparameter sweep of the stage-2 target model: learning rate and warmup, three seeds each (12 runs), then summary.
# Usage: GPU=<id> PYTHON=<python of the analysis environment> bash stage2_targets/discarded/hyperparameter_sweep.sh
# No `set -e`: one crashed run must not stop the others.
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export CUDA_VISIBLE_DEVICES=${GPU:-0}

OUT_ROOT=results/models/hyperparameter_sweep
mkdir -p "$OUT_ROOT"
FAILED=""

run_one () {
  local lr=$1 warmup=$2 seed=$3
  local tag="lr${lr}_wu${warmup}_s${seed}"
  echo "=== $tag ==="
  nice -n 19 $P stage2_targets/method/finetune_xlmr_target.py \
    --dataset resources/hatexplain/dataset.json \
    --divisions resources/hatexplain/post_id_divisions.json \
    --model xlm-roberta-large --epochs 6 --batch-size 32 \
    --lr "$lr" --warmup-ratio "$warmup" --seed "$seed" --no-save-model \
    --out-dir "$OUT_ROOT/$tag" || FAILED="$FAILED $tag"
}

for seed in 42 43 44; do
  for lr in 1e-5 2e-5 3e-5; do
    run_one "$lr" 0.1 "$seed"
  done
  run_one 2e-5 0.0 "$seed"
done

[ -n "$FAILED" ] && echo "RUNS THAT CRASHED (not merely collapsed):$FAILED"

$P stage2_targets/discarded/hyperparameter_sweep_summary.py --sweep-dir "$OUT_ROOT" --out results/stage2_targets/discarded/xlmr_target_sweep.csv

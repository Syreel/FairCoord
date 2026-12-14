#!/bin/bash
# Hyperparameter check of the stage-3 recipe on HateDay, inside the training folds of member 0 (GPU);
# LANGS="es ar fr" runs one model per language instead, CONFIGS="lr:warmup:seed ..." only those points.
# Usage: GPU=<id> PYTHON=<env python> [LANGS="es ar fr"] [CONFIGS="..."] bash stage3_hate/benchmarks/recipe_sweep.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
LANGS=${LANGS:-}                                # empty: the multilingual model of the ensemble
SPLIT="--no-es-superset --epochs 6 --cv-folds 5 --cv-fold 0 --cv-inner 1 --split-seed 43"
if [ -z "$LANGS" ]; then
  WORK=results/stage3_hate/benchmarks/hyperparameter_sweep; STOP="--stop-epoch 4"; LANGS=all
  GRID="5e-6:0.0:43 5e-6:0.1:43 1e-5:0.0:43 1e-5:0.1:43 2e-5:0.0:43 2e-5:0.1:43 3e-5:0.0:43 3e-5:0.1:43 1e-5:0.1:44"
else
  WORK=results/stage3_hate/discarded/per_language_sweep; STOP=""
  GRID="1e-5:0.1:43 3e-5:0.1:43"
fi
CONFIGS=${CONFIGS:-$GRID}
mkdir -p $WORK/log
LOG=$WORK/log/recipe_sweep.log
say () { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a $LOG; }
run () { nice -n 19 "$@"; }

for L in $LANGS; do
  [ "$L" = all ] && LOPT="" || LOPT="--language $L"
  for C in $CONFIGS; do
    IFS=: read -r LR W S <<< "$C"
    T=${L}_lr${LR}_wu${W}_s$S
    [ -f $WORK/$T/report.json ] && { say "$T: done, skipped"; continue; }
    say "$T: training"
    run $P stage3_hate/method/finetune_xlmr_hate.py $SPLIT $STOP $LOPT --lr $LR --warmup-ratio $W --seed $S \
      --eval-size 100000 --no-save-model --out-dir $WORK/$T >> $WORK/log/$T.log 2>&1
    say "$T: exit $?"
  done
done

say "summary"
$P stage3_hate/benchmarks/recipe_sweep_summary.py --work-dir $WORK --out $WORK.csv >> $LOG 2>&1
say "summary: exit $?"
say "done"

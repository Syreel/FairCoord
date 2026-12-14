#!/bin/bash
# One stage-3 model per language on the folds of the ensemble members, then the out-of-fold comparison (GPU);
# the retrained Arabic model: LANGS=ar LR=3e-5 STOP=4 WORK=results/stage3_hate/discarded/per_language_tuned.
# Usage: GPU=<id> PYTHON=<env python> [LANGS=... LR=... STOP=... WORK=...] bash stage3_hate/discarded/per_language_models.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
WORK=${WORK:-results/stage3_hate/discarded/per_language}  # per-language, per-fold held-out scores and logs
LANGS=${LANGS:-"es ar fr en"}
RECIPE="--no-es-superset --epochs 6 --stop-epoch ${STOP:-3} --lr ${LR:-1e-5}"
mkdir -p $WORK/log
LOG=$WORK/log/per_language_models.log
say () { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a $LOG; }
run () { nice -n 19 "$@"; }

for L in $LANGS; do
  for F in 0 1 2 3 4; do
    S=$WORK/$L/fold$F/heldout_scores.parquet
    [ -f $S ] && { say "$L fold $F: done, skipped"; continue; }
    say "$L fold $F: training"
    run $P stage3_hate/method/finetune_xlmr_hate.py $RECIPE --language $L --cv-folds 5 --cv-fold $F \
      --heldout-out $S --no-save-model --out-dir $WORK/$L/fold$F >> $WORK/log/${L}_fold$F.log 2>&1
    say "$L fold $F: exit $?"
    [ -f $S ] || { say "$L fold $F: no scores, stopping"; exit 1; }
  done
done

say "compare"
$P stage3_hate/discarded/per_language_compare.py --work-dir $WORK --languages $LANGS \
  --out $WORK.csv >> $LOG 2>&1
say "compare: exit $?"
say "done"

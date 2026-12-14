#!/bin/bash
# Stage 4 on the four operations: fairness, systematic and serial behaviour (CPU only).
# Usage: PYTHON=<python of the analysis environment> bash stage4_analysis/method/run_stage4.sh [operation ...]
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
export CG_ROOT=${CG_ROOT:-$PWD/networks/CoordGalaxy}       # saved CoordGalaxy outputs: partitions and networks
S3=results/stage3_hate                                     # posts with groups (stage 2) and hate scores (stage 3)
RECALL=results/classification_fairness/chain_fairness.csv
OUT=results/stage4_analysis
mkdir -p $OUT/log
LOG=$OUT/log/run_stage4.log
: > $LOG
say () { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
run () { n=$1; shift; nice -n 19 $P "$@" > $OUT/log/$n.log 2>&1; say "$n exit $?"; }

OPERATIONS=${*:-venezuela1 ecuador uae iran1}
for C in $OPERATIONS; do
  F=$S3/${C}_full.csv
  [ -f "$F" ] || { say "$C: no stage-3 file, skipped"; continue; }
  say "=== $C ==="
  # Coordination fairness
  run ${C}_volume          stage4_analysis/method/fairness/volume_bands.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_distribution    stage4_analysis/method/fairness/target_distribution.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_view            stage4_analysis/method/fairness/community_view.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_hostility       stage4_analysis/method/fairness/hostility_comparisons.py --input $F --out-prefix $OUT/${C}_full_all
  run ${C}_concentration   stage4_analysis/method/fairness/concentration_vs_control.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_pairs           stage4_analysis/method/fairness/target_pairs.py --input $F --out-prefix $OUT/${C}_full --recall-csv $RECALL
  # Systematic behaviour
  run ${C}_lift            stage4_analysis/method/systematic_behaviour/target_lift.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_position        stage4_analysis/method/systematic_behaviour/network_position.py --dataset $C --pipeline-csv $F \
      --timeline datasets/${C}_full_posts.csv --out-prefix $OUT/${C}_full
  run ${C}_contribution    stage4_analysis/method/systematic_behaviour/network_hate_contribution.py --dataset $C --pipeline-csv $F
  run ${C}_assortativity   stage4_analysis/method/systematic_behaviour/assortativity.py --dataset $C --n-perm 10000 \
      --pipeline-csv $F --timeline datasets/${C}_full_posts.csv --out-prefix $OUT/${C}_full
  # Serial behaviour
  run ${C}_spikes          stage4_analysis/method/serial_behaviour/target_spikes.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_regularity      stage4_analysis/method/serial_behaviour/attack_regularity.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_temporal        stage4_analysis/method/serial_behaviour/temporal_targets.py --input $F --out-prefix $OUT/${C}_full
  run ${C}_sync            stage4_analysis/method/serial_behaviour/sync_vs_control.py --input $F --out-prefix $OUT/${C}_full
done

# Across operations, after the per-operation outputs they read.
run time_concentration stage4_analysis/method/serial_behaviour/time_concentration.py
run regularity_summary stage4_analysis/method/serial_behaviour/attack_regularity.py --summary
run contribution_summary stage4_analysis/method/systematic_behaviour/network_hate_contribution.py --summary
say "done"

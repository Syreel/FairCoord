#!/bin/bash
# The figures and LaTeX tables of the paper from the results on disk (CPU), each in the type size and mode it is printed in.
# Usage: PYTHON=<python of the analysis environment> bash plotting/make_figures.sh
set -u
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-python}
unset FAIRCOORD_BIG FAIRCOORD_PAPER FAIRCOORD_BIG_FONT FAIRCOORD_PDF
BIG="FAIRCOORD_BIG=1"
PAPER="FAIRCOORD_PAPER=1"
fig () {   # fig <label> [VARIABLE=value ...] <script and arguments>
  local label=$1; shift
  nice -n 19 env "$@" > /dev/null; echo "$label: exit $?"
}
fig composition $P plotting/plot_composition.py
fig hostility_range $BIG FAIRCOORD_BIG_FONT=22 $P plotting/plot_hostility_range.py
fig target_assortativity $PAPER $P plotting/plot_target_assortativity.py --legend-apart
fig target_lift $PAPER $P plotting/plot_target_lift.py --legend-apart
fig span_words_selected $P plotting/plot_span_words.py selected
fig span_communities $PAPER $P plotting/plot_span_words.py appendix
fig synchrony_selected $P plotting/plot_synchrony_selected.py
fig targets_over_time_selected $P plotting/plot_targets_over_time_selected.py
fig experimental $BIG $PAPER $P plotting/plot_experimental.py
fig finetune_loss $BIG $PAPER $P plotting/plot_finetune_loss.py
fig mentions_hate $P plotting/table_mentions_hate.py
fig threshold_sweep $BIG $PAPER $P stage2_targets/benchmarks/threshold_sweep.py --from-csv --languages fr ar
for C in venezuela1 uae ecuador iran1; do
  fig "volume_bands $C" $BIG $PAPER FAIRCOORD_BIG_FONT=36 $P stage4_analysis/method/fairness/volume_bands.py --from-csv \
    --input results/stage3_hate/${C}_full.csv --out-prefix results/stage4_analysis/${C}_full
done

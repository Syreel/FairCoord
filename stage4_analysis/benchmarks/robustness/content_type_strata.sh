#!/bin/bash
# Rerun target_distribution, volume_bands and concentration_vs_control, unchanged, inside each content type (CPU).
# Usage: PYTHON=<python> bash stage4_analysis/benchmarks/robustness/content_type_strata.sh
#        then python stage4_analysis/benchmarks/robustness/content_type_strata_compare.py
# Strata: "own" (original + reply) and "retweet". Coverage still comes from the full timeline; volume bands count
# volume inside the stratum.
set -u
cd "$(dirname "$0")/../../.." || exit 1
P=${PYTHON:-python}
HATE_DIR=${HATE_DIR:-results/stage3_hate}          # stage-3 output (ensemble)
OUT=results/stage4_analysis/benchmarks/content_type_strata
TMP=$(mktemp -d)                                  # filtered inputs, too large to keep
trap 'rm -rf $TMP' EXIT

for S in own retweet; do
  mkdir -p $OUT/$S $TMP/$S
  for C in venezuela1 ecuador uae iran1; do
    $P - "$HATE_DIR/${C}_full.csv" "$TMP/$S/${C}_full.csv" "$S" <<'PY'
import sys
import pandas as pd
src, dst, stratum = sys.argv[1:]
d = pd.read_csv(src, low_memory=False)
keep = d.contentType.eq("retweet") if stratum == "retweet" else d.contentType.isin(["original", "reply"])
d[keep].to_csv(dst, index=False)
PY
    T=datasets/${C}_full_posts.csv
    for s in target_distribution volume_bands concentration_vs_control; do
      extra="--timeline $T"; [ $s = volume_bands ] && extra=""   # volume_bands has no coverage guard
      nice -n 19 $P stage4_analysis/method/fairness/$s.py --input $TMP/$S/${C}_full.csv --out-prefix $TMP/$S/out/${C}_full $extra \
        > $OUT/$S/${C}_$s.log 2>&1
      echo "$C $S $s exit $?"
    done
  done
  mkdir -p $OUT/$S/csv && cp $TMP/$S/out/fairness/csv/*.csv $OUT/$S/csv/
done

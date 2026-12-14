#!/bin/bash
# Stage 1 benchmarks: coverage and purity of the partition, and the communities analysed (CPU). The stability of the
# partition needs CoordGalaxy's environment: partition_stability.py --operation <op>.
# Usage: PYTHON=<python of the analysis environment> bash stage1_coordination/benchmarks/run_benchmarks.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-python}
for S in coverage_purity analysed_communities; do
  nice -n 19 $P stage1_coordination/benchmarks/$S.py > /dev/null; echo "$S: exit $?"
done

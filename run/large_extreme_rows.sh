#!/bin/sh
# The large-extreme law for several added rows, 25.12.2026, on TabICLv2. Rules M0 to M4
# are in PREREGISTRATION.md; verdicts from `python -m analysis.large_extreme_rows`.
# About 5 minutes for the profile, 90 for one member and 30 for eight, four threads.
#
#     sh run/large_extreme_rows.sh
set -x
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PY:-.venvs/tfm/Scripts/python.exe}

MODELS=TabICLv2 SEEDS=10 N_TRAIN=2000 N_EST=1 ROWS=1,2,5,10,20,50,100,200 \
  OUTPUT=large_extreme_profile.csv $PY -u experiments/h2_leverage/large_extreme_profile.py

MODELS=TabICLv2 XI=0.3,0.7,0.9 SEEDS=10 N_TRAIN=2000 N_EST=1 ROWS=2,5,20 \
  PATTERNS=equal,graded,signs DOSES=20000 OUTPUT=large_extreme_rows_tabicl_nest1.csv \
  $PY -u experiments/h2_leverage/large_extreme_rows.py

MODELS=TabICLv2 XI=0.7 SEEDS=10 N_TRAIN=2000 N_EST=8 ROWS=5 PATTERNS=equal DOSES=20000 \
  OUTPUT=large_extreme_rows_tabicl_nest8.csv \
  $PY -u experiments/h2_leverage/large_extreme_rows.py

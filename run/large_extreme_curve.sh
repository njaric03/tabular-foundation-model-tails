#!/bin/sh
# The whole response curve of TabICLv2 to one added row, 24.12.2026: eighteen sd shifts
# from 2 to 20000 at two tail indices no earlier run of `large_extreme.py` used. Rules C1
# to C4 are in PREREGISTRATION.md; verdicts and the figure from
# `python -m analysis.large_extreme_curve`. About 15 minutes, four threads.
#
#     sh run/large_extreme_curve.sh
set -x
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PY:-.venvs/tfm/Scripts/python.exe}

MODELS=TabICLv2 XI=0.5,0.8 SEEDS=10 N_TRAIN=2000 N_EST=1 \
  DOSES=2,4,7,10,20,35,50,100,200,500,1000,2000,3000,4000,5000,7000,10000,20000 \
  OUTPUT=large_extreme_curve_tabicl.csv $PY -u experiments/h2_leverage/large_extreme.py

# Eight members, written on the same day after the outcome at one; about 100 minutes.
MODELS=TabICLv2 XI=0.5,0.8 SEEDS=10 N_TRAIN=2000 N_EST=8 \
  DOSES=2,4,7,10,20,35,50,100,200,500,1000,2000,3000,4000,5000,7000,10000,20000 \
  OUTPUT=large_extreme_curve_tabicl_nest8.csv $PY -u experiments/h2_leverage/large_extreme.py

# TabDPT, one member, in its own environment (PY_TABDPT); about 50 minutes.
MODELS=TabDPT XI=0.5,0.8 SEEDS=10 N_TRAIN=2000 N_EST=1 \
  DOSES=2,4,7,10,20,35,50,100,200,500,1000,2000,3000,4000,5000,7000,10000,20000 \
  OUTPUT=large_extreme_curve_tabdpt.csv \
  ${PY_TABDPT:-.venvs/tabdpt/Scripts/python.exe} -u experiments/h2_leverage/large_extreme.py

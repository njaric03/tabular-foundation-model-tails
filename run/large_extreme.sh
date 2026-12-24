#!/bin/sh
# The large-extreme law of 24.12.2026: the response of TabICLv2 to one added row against
# the model's own prediction on the context (0, ..., 0, 1), at one and at eight members.
# Rules L0 to L4 are in PREREGISTRATION.md; verdicts from `python -m analysis.large_extreme`.
# About 15 minutes at one member and 2 hours at eight, four threads.
#
#     sh run/large_extreme.sh
set -x
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PY:-.venvs/tfm/Scripts/python.exe}

for N in 1 8; do
  MODELS=TabICLv2 XI=0.3,0.7,0.9 DOSES=4,20,50,1000,5000,20000 SEEDS=10 N_TRAIN=2000 \
    N_EST=$N OUTPUT=large_extreme_tabicl_nest$N.csv \
    $PY -u experiments/h2_leverage/large_extreme.py
done

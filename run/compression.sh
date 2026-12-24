#!/bin/sh
# The compression and the row apart, 24.12.2026: TabICLv2 on standardised contexts the
# library cannot build. Rules K0 to K3 are in PREREGISTRATION.md; verdicts from
# `python -m analysis.compression`. About 20 minutes at one member and 35 at eight,
# four threads.
#
#     sh run/compression.sh
set -x
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PY:-.venvs/tfm/Scripts/python.exe}

XI=0.3,0.7,0.9 DOSES=4,20,50 SEEDS=10 N_TRAIN=2000 N_EST=1 \
  OUTPUT=compression_tabicl_nest1.csv $PY -u experiments/h2_leverage/compression.py
XI=0.7 DOSES=20,50 SEEDS=10 N_TRAIN=2000 N_EST=8 \
  OUTPUT=compression_tabicl_nest8.csv $PY -u experiments/h2_leverage/compression.py

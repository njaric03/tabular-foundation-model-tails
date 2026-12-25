#!/bin/sh
# The large-extreme law for several rows on the other models, 25.12.2026. Rules N0 to N2
# are in PREREGISTRATION.md; verdicts from `python -m analysis.large_extreme_rows`.
# One model per call. TabPFN runs on the GPU in float32, TabDPT on the CPU.
#
#     sh run/large_extreme_rows_others.sh TabPFN-V3
#     sh run/large_extreme_rows_others.sh TabPFN-v3.5
#     sh run/large_extreme_rows_others.sh TabDPT
set -x
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
PY=${PY:-.venvs/tfm/Scripts/python.exe}
export MODELS=$1 XI=0.7 SEEDS=10 N_TRAIN=2000 DOSES=20000

if [ "$1" = TabDPT ]; then
  N_EST=1 ROWS=1,2,5,10,20,50,100,200 OUTPUT=large_extreme_profile_tabdpt.csv \
    $PY -u experiments/h2_leverage/large_extreme_profile.py
  N_EST=1 ROWS=2,5,20 PATTERNS=equal,signs OUTPUT=large_extreme_rows_tabdpt.csv \
    $PY -u experiments/h2_leverage/large_extreme_rows.py
  exit
fi

# TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
unset TFM_STRICT
export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32
N_EST=1 ROWS=1,2,5,10,20,50,100,200 OUTPUT=large_extreme_profile_$1.csv \
  $PY -u experiments/h2_leverage/large_extreme_profile.py
N_EST=1 ROWS=2,5,20 PATTERNS=equal,graded,signs OUTPUT=large_extreme_rows_$1_nest1.csv \
  $PY -u experiments/h2_leverage/large_extreme_rows.py
N_EST=8 ROWS=5,20 PATTERNS=equal,signs OUTPUT=large_extreme_rows_$1_nest8.csv \
  $PY -u experiments/h2_leverage/large_extreme_rows.py

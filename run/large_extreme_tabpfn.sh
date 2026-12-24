#!/bin/sh
# The large-extreme law of 24.12.2026 on TabPFN, on the GPU in float32, at one and at
# eight members. Rules P0 to P3 are in PREREGISTRATION.md; verdicts from
# `python -m analysis.large_extreme`. One model per call.
#
#     sh run/large_extreme_tabpfn.sh TabPFN-V3
#     sh run/large_extreme_tabpfn.sh TabPFN-v3.5
set -x
# TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
unset TFM_STRICT
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32
PY=${PY:-.venvs/tfm/Scripts/python.exe}

for N in 1 8; do
  MODELS=$1 XI=0.3,0.7,0.9 DOSES=4,20,50,1000,5000,20000 SEEDS=10 N_TRAIN=2000 \
    N_EST=$N OUTPUT=large_extreme_$1_nest$N.csv \
    $PY -u experiments/h2_leverage/large_extreme.py
done

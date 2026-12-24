#!/bin/sh
# The large-extreme law of 24.12.2026 on TabPFN, on the GPU in float32, at one and at
# eight members. Rules P0 to P3 are in PREREGISTRATION.md; verdicts from
# `python -m analysis.large_extreme`. One model per call.
#
#     sh run/large_extreme_tabpfn.sh TabPFN-V3
#     sh run/large_extreme_tabpfn.sh TabPFN-v3.5
#     sh run/large_extreme_tabpfn.sh TabPFN-V3 curve
#     sh run/large_extreme_tabpfn.sh TabPFN-v3.5 curve
set -x
# TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
unset TFM_STRICT
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32
PY=${PY:-.venvs/tfm/Scripts/python.exe}

if [ "$2" = curve ]; then
  # The whole curve, rules PC1 and PC2: eighteen shifts at two tail indices.
  for N in 1 8; do
    MODELS=$1 XI=0.5,0.8 SEEDS=10 N_TRAIN=2000 N_EST=$N \
      DOSES=2,4,7,10,20,35,50,100,200,500,1000,2000,3000,4000,5000,7000,10000,20000 \
      OUTPUT=large_extreme_curve_$1_nest$N.csv \
      $PY -u experiments/h2_leverage/large_extreme.py
  done
  exit
fi

for N in 1 8; do
  MODELS=$1 XI=0.3,0.7,0.9 DOSES=4,20,50,1000,5000,20000 SEEDS=10 N_TRAIN=2000 \
    N_EST=$N OUTPUT=large_extreme_$1_nest$N.csv \
    $PY -u experiments/h2_leverage/large_extreme.py
done

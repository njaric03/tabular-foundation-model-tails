#!/bin/sh
# The log where it is not the natural scale of the target (25.12.2026): log_scale.py on
# five designs, one model per call, each with its own output (rule 1). Predictions S0 to S7
# are in PREREGISTRATION.md, verdicts from `python -m analysis.log_scale`.
#
#     sh run/log_scale.sh MODEL N        CPU, one or eight members; trees take N = 1
#     sh run/log_scale.sh MODEL N gpu    the same on the GPU in float32
#
# DESIGNS=... PART=_p1 runs a part of the designs into its own file.
set -x
export OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
case "$1" in
Tab*) OUT=log_scale_$1_nest$2 ;;
*) OUT=log_scale_$1 ;;
esac
# xi 0.9 only where a cell is cheap; no prediction reads it.
[ "$2" = 1 ] && X=0.7,0.9 || X=0.7
if [ "$3" = gpu ]; then
  # TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
  unset TFM_STRICT
  export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32 TABICL_DEVICE=cuda TABICL_PRECISION=fp32
  X=0.7
fi
DESIGNS=${DESIGNS:-scale,shift5,shift20,lognormal,segment} MODELS=$1 N_EST=$2 XI=$X \
  SD_SHIFTS=1,20 SEEDS=20 N_TRAIN=2000 N_TEST=900 OUTPUT=${OUT}${PART}.csv \
  ${PY:-.venvs/tfm/Scripts/python.exe} -u experiments/h3_repair/log_scale.py

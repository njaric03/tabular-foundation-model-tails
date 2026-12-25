#!/bin/sh
# Designs whose features move the location far enough that a constant forecast is wrong
# (25.12.2026): log_scale.py on shift200 and shift1000, one model per call, each with its
# own output (rule 1). Predictions L1 to L5 and N1 to N6 are in PREREGISTRATION.md, verdicts from
# `python -m analysis.log_location`. The tuned trees need tune_trees.py to have run.
#
#     sh run/log_location.sh MODEL N        CPU, one or eight members; trees take N = 1
#     sh run/log_location.sh MODEL N gpu    the same on the GPU in float32
#
# DESIGNS=... PART=_p1 runs a part of the designs into its own file.
set -x
export OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
case "$1" in
Tab*) OUT=log_location_$1_nest$2 ;;
*) OUT=log_location_$1 ;;
esac
if [ "$3" = gpu ]; then
  # TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
  unset TFM_STRICT
  export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32 TABICL_DEVICE=cuda TABICL_PRECISION=fp32
fi
DESIGNS=${DESIGNS:-shift200,shift1000} MODELS=$1 N_EST=$2 XI=0.7 \
  SD_SHIFTS=1,20 SEEDS=20 N_TRAIN=2000 N_TEST=900 OUTPUT=${OUT}${PART}.csv \
  ${PY:-.venvs/tfm/Scripts/python.exe} -u experiments/h3_repair/log_scale.py

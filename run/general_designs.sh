#!/bin/sh
# Tail shape by context size over five tail families, and the added row, the cap and the log
# on generators drawn at random (25.12.2026). One model per call, each with its own outputs
# (rule 1). Predictions G1 to G5 and R1 to R5 are in PREREGISTRATION.md, verdicts from
# `python -m analysis.general_designs`.
#
#     sh run/general_designs.sh MODEL N        CPU, one or eight members; GBM takes N = 1
#     sh run/general_designs.sh MODEL N gpu    the same on the GPU in float32
#     sh run/general_designs.sh informed       the reference fit, a few minutes
#
# STEPS picks from: fixed random row. All three by default. N_GRID=... PART=_p1 runs a part of
# the context sizes into its own file, and so do FAMILIES=... (fixed) and SD_SHIFTS=... (row).
set -x
export OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
PY=${PY:-.venvs/tfm/Scripts/python.exe}
case "$1" in
Tab*) OUT=$1_nest$2 ;;
*) OUT=$1 ;;
esac
if [ "$3" = gpu ]; then
  # TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
  unset TFM_STRICT
  export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32 TABICL_DEVICE=cuda TABICL_PRECISION=fp32
fi
[ "$1" = informed ] && STEPS=fixed
export MODELS=$1 N_EST=${2:-1} N_TEST=900
for step in ${STEPS:-fixed random row}; do
  case $step in
  fixed) DESIGNS=fixed SEEDS=20 N_GRID=${N_GRID:-500,2000,8000} \
    OUTPUT=tail_share_${OUT}_fixed${PART}.csv \
    $PY -u experiments/h1_shape_vs_scale/tail_share.py ;;
  random) DESIGNS=random SEEDS=60 N_GRID=${N_GRID:-500,2000,8000} \
    OUTPUT=tail_share_${OUT}_random${PART}.csv \
    $PY -u experiments/h1_shape_vs_scale/tail_share.py ;;
  row) SD_SHIFTS=${SD_SHIFTS:-1,20,50} SEEDS=60 N_TRAIN=2000 \
    OUTPUT=random_generators_${OUT}${PART}.csv \
    $PY -u experiments/h3_repair/random_generators.py ;;
  esac
done

#!/bin/sh
# What a model pays for the share of the tail shape it does not follow, 25.12.2026. Rules
# Z1 to Z4 are in PREREGISTRATION.md; verdicts from `python -m analysis.cost_of_shape`.
# One model per call, each with its own output.
#
#     sh run/cost_of_shape.sh TabICLv2 1        CPU
#     sh run/cost_of_shape.sh GBM
#     sh run/cost_of_shape.sh TabPFN-V3 8 gpu   the GPU in float32
set -x
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
PY=${PY:-.venvs/tfm/Scripts/python.exe}
case "$1" in
Tab*) OUT=$1_nest$2 ;;
*) OUT=$1 ;;
esac
if [ "$3" = gpu ]; then
  unset TFM_STRICT
  export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32 TABICL_DEVICE=cuda TABICL_PRECISION=fp32
fi
MODELS=$1 N_EST=${2:-1} N_GRID=${N_GRID:-2000,8000} SEEDS=10 N_TEST=900 OUTPUT=cost_of_shape_$OUT.csv \
  $PY -u experiments/h1_shape_vs_scale/cost_of_shape.py

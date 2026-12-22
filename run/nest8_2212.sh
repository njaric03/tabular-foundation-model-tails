#!/bin/sh
# Capping, log and the target transform at eight members, 22.12.2026. One process writes
# one file (rule 1), so the segment is split by shift and the unit error by table; the
# parts run side by side at THREADS threads each. Predictions in docs/predictions_2212.md,
# verdicts from analysis/nest8_2212.py.
#
#     sh run/nest8_2212.sh segment MODEL SHIFT           raw, clip, log
#     sh run/nest8_2212.sh unit MODEL TABLE              raw, clip, log
#     sh run/nest8_2212.sh y_half TABLE                  TabICLv2, raw, half transform
#     sh run/nest8_2212.sh y_none TABLE                  TabPFN-V3, raw, TABPFN_Y=none
#     sh run/nest8_2212.sh raw MODEL TABLE MEMBERS       the raw arm alone
#     sh run/nest8_2212.sh cclip_segment MODEL SHIFT     raw, clip, cclip
#     sh run/nest8_2212.sh cclip_unit MODEL TABLE        raw, clip, cclip
set -x
# TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
unset TFM_STRICT
export OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
PY=${PY:-.venvs/tfm/bin/python}
SEG="XI=0.7 CLIP_C=200 SEEDS=20 N_TRAIN=2000 N_TEST=5000 N_EST=8"
UNIT="REPEATS=20 N_FIT=2000 N_TEST=1000 CLIP_C=200"
legit() { env $SEG "$@" $PY -u experiments/h3_repair/legit_segment.py; }
confirm() { env $UNIT "$@" $PY -u experiments/h3_repair/unit_error_confirm.py; }

case "$1" in
segment) legit MODELS=$2 SD_SHIFTS=$3 ARMS=raw,clip,log \
  OUTPUT=legit_segment_nest8_$2_s$3.csv ;;
cclip_segment) legit MODELS=$2 SD_SHIFTS=$3 ARMS=raw,clip,cclip \
  OUTPUT=legit_segment_cclip8_$2_s$3.csv ;;
unit) confirm N_EST=8 MODELS=$2 DATASETS=$3 ARMS=raw,clip,log \
  OUTPUT=unit_error_confirm_nest8_$2_$3.csv ;;
cclip_unit) confirm N_EST=8 MODELS=$2 DATASETS=$3 ARMS=raw,clip,cclip \
  OUTPUT=unit_error_confirm_cclip8_$2_$3.csv ;;
y_half) env $UNIT N_EST=8 MODELS=TabICLv2 DATASETS=$2 ARMS=raw \
  OUTPUT=unit_error_confirm_yhalf_$2.csv \
  $PY -u experiments/h3_repair/unit_error_yhalf.py ;;
y_none) confirm N_EST=8 MODELS=TabPFN-V3 DATASETS=$2 ARMS=raw TABPFN_Y=none \
  OUTPUT=unit_error_confirm_ynone_$2.csv ;;
raw) confirm N_EST=$4 MODELS=$2 DATASETS=$3 ARMS=raw \
  OUTPUT=unit_error_confirm_raw$4_$2_$3.csv ;;
*) sed -n 2,16p "$0" >&2; exit 2 ;;
esac

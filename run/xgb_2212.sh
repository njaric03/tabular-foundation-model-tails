#!/bin/sh
# XGBoost on every synthetic measurement that carries GBM, plus the dose curve, on the
# grids of those rows (22.12.2026). One part per call, each with its own outputs (rule 1),
# so the parts run side by side on one thread each.
#
#     sh run/xgb_2212.sh h1
#     M=XGB-tuned TAG=xgb_tuned sh run/xgb_2212.sh h1
#     parts: h1 influence n10k segment recalibration dose
set -x
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-.venvs/tfm/Scripts/python.exe}
M=${M:-XGB}
TAG=${TAG:-xgb}

case "$1" in
h1)
  for S in shape_of_x scale_of_x; do
    env MODELS=$M N_EST=1 SEEDS=20 OUTPUT=${S}_$TAG.csv \
      $PY -u experiments/h1_shape_vs_scale/$S.py
  done
  ;;
influence)
  env MODELS=$M XI=0.3,0.7 DOSES=1,3,10,100 SEEDS=5 N_EST=1 OUTPUT=influence_$TAG.csv \
    $PY -u experiments/h2_leverage/influence.py
  for P in centre edge random; do
    env MODELS=$M DOSE_MODE=sd XI=0.3,0.7 DOSES=2,4,10,20,50 SEEDS=5 N_EST=1 POSITION=$P \
      OUTPUT=influence_sd_pos_${P}_$TAG.csv $PY -u experiments/h2_leverage/influence.py
  done
  ;;
n10k)
  env MODELS=$M DOSE_MODE=sd XI=0.7 DOSES=4,20 SEEDS=5 N_TRAIN=10000 N_EST=1 \
    POSITION=centre OUTPUT=influence_sd_n10k_$TAG.csv \
    $PY -u experiments/h2_leverage/influence.py
  ;;
segment)
  env MODELS=$M XI=0.7 SD_SHIFTS=1,20 CLIP_C=200 SEEDS=20 N_TRAIN=2000 N_TEST=5000 N_EST=1 \
    ARMS=raw,clip,log,cclip OUTPUT=legit_segment_$TAG.csv \
    $PY -u experiments/h3_repair/legit_segment.py
  ;;
recalibration)
  env MODELS=$M XI=0.7 SD_SHIFTS=1,20 CLIP_C=200 SEEDS=20 N_TRAIN=2000 N_CALIB=2000 \
    N_TEST=5000 N_EST=1 OUTPUT=recalibration_$TAG.csv \
    $PY -u experiments/h3_repair/recalibration.py
  ;;
dose)
  env MODEL=$M XI=0.7,0.9 SD_SHIFTS=1,4,20,50 CLIP_C=200 ARMS=raw,clip,log SEEDS=20 \
    N_TRAIN=2000 N_TEST=900 N_EST=1 OUTPUT=clip_context_dose_$TAG.csv \
    $PY -u experiments/h3_repair/clip_context.py
  ;;
*)
  echo "usage: sh run/xgb_2212.sh h1|influence|n10k|segment|recalibration|dose" >&2
  exit 2
  ;;
esac

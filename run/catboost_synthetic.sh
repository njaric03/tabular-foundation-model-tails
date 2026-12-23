#!/bin/sh
# CatBoost through every measurement on synthetic data that has GBM rows, on the same grids,
# plus the dose curve of run/dose_ensemble.sh. MODEL=CB is the fixed configuration, whose
# shape_of_x and scale_of_x rows come from run/catboost.sh; MODEL=CB-tuned runs those too.
# CatBoost's output does not depend on the thread count, which CB-tuned takes from
# OMP_NUM_THREADS and CB from the cores taskset leaves it. Each output has one writer, four
# cores in all.
#
#     sh run/catboost_synthetic.sh
#     MODEL=CB-tuned TAG=catboost_tuned sh run/catboost_synthetic.sh
set -x
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
export N_EST=1
PY=${PY:-.venvs/tfm/Scripts/python.exe}
export MODEL=${MODEL:-CB}
export MODELS=$MODEL
TAG=${TAG:-catboost}
LOG=${LOG:-_lokalno/logs}
H1=experiments/h1_shape_vs_scale
H2=experiments/h2_leverage
H3=experiments/h3_repair
mkdir -p "$LOG"

segment() {
  OMP_NUM_THREADS=2 XI=0.7 SEEDS=20 SD_SHIFTS=1,20 N_TRAIN=2000 N_TEST=5000 CLIP_C=200 \
    ARMS=raw,clip,log,cclip OUTPUT=legit_segment_$TAG.csv \
    taskset -c 0,1 $PY -u $H3/legit_segment.py
}

dose() {
  XI=0.7,0.9 SEEDS=20 SD_SHIFTS=1,4,20,50 N_TRAIN=2000 N_TEST=900 CLIP_C=200 \
    ARMS=raw,clip,log OUTPUT=clip_context_dose_$TAG.csv \
    taskset -c 2 $PY -u $H3/clip_context.py
}

rest() {
  export SEEDS=5
  if [ "$MODEL" != CB ]; then
    SEEDS=20 OUTPUT=shape_of_x_$TAG.csv taskset -c 3 $PY -u $H1/shape_of_x.py
    SEEDS=20 OUTPUT=scale_of_x_$TAG.csv taskset -c 3 $PY -u $H1/scale_of_x.py
  fi
  XI=0.3,0.7 DOSES=1,3,10,100 OUTPUT=influence_max_$TAG.csv \
    taskset -c 3 $PY -u $H2/influence.py
  XI=0.3,0.7 DOSE_MODE=sd DOSES=2,4,10,20,50 OUTPUT=influence_sd_$TAG.csv \
    taskset -c 3 $PY -u $H2/influence.py
  for P in edge random; do
    XI=0.3,0.7 DOSE_MODE=sd DOSES=2,4,10,20,50 POSITION=$P \
      OUTPUT=influence_sd_pos_${P}_$TAG.csv taskset -c 3 $PY -u $H2/influence.py
  done
  XI=0.7 DOSE_MODE=sd DOSES=4,20 N_TRAIN=10000 OUTPUT=influence_sd_n10k_$TAG.csv \
    taskset -c 3 $PY -u $H2/influence.py
  XI=0.7 SEEDS=20 SD_SHIFTS=1,20 N_TRAIN=2000 N_CALIB=2000 N_TEST=5000 CLIP_C=200 \
    OUTPUT=recalibration_$TAG.csv taskset -c 3 $PY -u $H3/recalibration.py
}

segment > "$LOG/segment_$TAG.log" 2>&1 &
dose > "$LOG/dose_$TAG.log" 2>&1 &
rest > "$LOG/rest_$TAG.log" 2>&1 &
wait

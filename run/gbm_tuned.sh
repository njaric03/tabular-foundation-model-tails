#!/bin/sh
# GBM with tuned hyperparameters through every measurement on synthetic data that has rows of
# the fixed GBM, on the same grids, and both configurations on the dose curve of
# run/dose_ensemble.sh, where GBM had none (22.12.2026). The search of common/tuned.py comes
# first. Four measurements at a time, one output each (rule 1), about 35 minutes on 4 cores.
#
#     sh run/gbm_tuned.sh
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-.venvs/tfm/Scripts/python.exe}
M=GBM-tuned
H1=experiments/h1_shape_vs_scale
H2=experiments/h2_leverage/influence.py
H3=experiments/h3_repair
mkdir -p results/trees
MODELS=$M $PY -u experiments/trees/tune_trees.py

SD="MODELS=$M XI=0.3,0.7 DOSE_MODE=sd DOSES=2,4,10,20,50 SEEDS=5 N_TRAIN=2000"
SEG="MODELS=$M XI=0.7 SD_SHIFTS=1,20 CLIP_C=200 SEEDS=20 N_TRAIN=2000 N_TEST=5000"
DOSE="XI=0.7,0.9 SD_SHIFTS=1,4,20,50 CLIP_C=200 ARMS=raw,clip,log SEEDS=20 N_TRAIN=2000 N_TEST=900"
xargs -P 4 -I{} sh -c 'env N_EST=1 {}' <<EOF
MODELS=$M SEEDS=20 OUTPUT=shape_of_x_gbm_tuned.csv $PY -u $H1/shape_of_x.py
MODELS=$M SEEDS=20 OUTPUT=scale_of_x_gbm_tuned.csv $PY -u $H1/scale_of_x.py
$SEG ARMS=raw,clip,log,cclip OUTPUT=legit_segment_gbm_tuned.csv $PY -u $H3/legit_segment.py
MODEL=$M $DOSE OUTPUT=clip_context_dose_gbm_tuned.csv $PY -u $H3/clip_context.py
$SEG N_CALIB=2000 OUTPUT=recalibration_gbm_tuned.csv $PY -u $H3/recalibration.py
MODEL=GBM $DOSE OUTPUT=clip_context_dose_gbm.csv $PY -u $H3/clip_context.py
MODELS=$M XI=0.7 DOSE_MODE=sd DOSES=4,20 SEEDS=5 N_TRAIN=10000 OUTPUT=influence_sd_n10k_gbm_tuned.csv $PY -u $H2
$SD POSITION=centre OUTPUT=influence_sd_gbm_tuned.csv $PY -u $H2
$SD POSITION=edge OUTPUT=influence_sd_pos_edge_gbm_tuned.csv $PY -u $H2
$SD POSITION=random OUTPUT=influence_sd_pos_random_gbm_tuned.csv $PY -u $H2
MODELS=$M XI=0.3,0.7 DOSES=1,3,10,100 SEEDS=5 N_TRAIN=2000 OUTPUT=influence_gbm_tuned.csv $PY -u $H2
EOF

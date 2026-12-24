#!/bin/sh
# XGBoost on the real-table measurements that carry GBM, on the grids of those rows
# (24.12.2026). One part per call, each with its own outputs (rule 1), so the parts run
# side by side on one thread each. The tuned model needs
# results/trees/hiperparametri_stvarni.csv from experiments/trees/tune_trees.py first.
#
#     sh run/xgb_real.sh influence
#     M=XGB-tuned TAG=xgb_tuned sh run/xgb_real.sh influence
#     parts: h1 influence confirm wide unit
#            mean (XGB only)   coverage clip prevalence (XGB has these rows already)
#
# DATASETS, where set, replaces the tables of a part, for tables that load later.
set -x
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TFM_STRICT=1
PY=${PY:-.venvs/tfm/Scripts/python.exe}
M=${M:-XGB}
TAG=${TAG:-xgb}
export MODELS=$M N_EST=1
WIDE="freMTPL2sev,Brazilian_houses,OnlineNewsPopularity,nyc-taxi-green-dec-2016,\
Job_Profitability,stock_fardamento02,Buzzinsocialmedia_Twitter,\
Airlines_DepDelay_10M,particulate-matter-ukair-2017"

case "$1" in
h1)
  env SEEDS=3 OUTPUT=dissociation_real_$TAG.csv \
    $PY -u experiments/h1_shape_vs_scale/dissociation_real.py
  ;;
coverage)
  env SEEDS=3 DOSES=0,100 OUTPUT=coverage_$TAG.csv \
    $PY -u experiments/h1_shape_vs_scale/empirical_coverage.py
  ;;
influence)
  env SEEDS=10 OUTPUT=influence_real_$TAG.csv $PY -u experiments/h2_leverage/influence_real.py
  ;;
prevalence)
  env DATASETS="${DATASETS:-$WIDE}" N_PER_BIN=5 OUTPUT=prevalence_models_wide_$TAG.csv \
    $PY -u experiments/h2_leverage/prevalence_models.py
  ;;
confirm)
  env REPEATS=20 N_FIT=2000 N_TEST=1000 CLIP_C=200 ARMS=raw,clip,log,cclip \
    OUTPUT=unit_error_confirm_$TAG.csv $PY -u experiments/h3_repair/unit_error_confirm.py
  ;;
clip)
  env CLIP_C=50,200 OUTPUT=clip_context_real_$TAG.csv \
    $PY -u experiments/h3_repair/clip_context_real.py
  ;;
wide)
  env DATASETS="${DATASETS:-Brazilian_houses,OnlineNewsPopularity}" CLIP_C=200 \
    VARIANTS=without_max,raw,clip_200 OUTPUT=clip_context_real_wide_$TAG.csv \
    $PY -u experiments/h3_repair/clip_context_real.py
  ;;
unit)
  env REPEATS=10 OUTPUT=unit_error_real_$TAG.csv $PY -u experiments/h3_repair/unit_error_real.py
  ;;
mean)
  env MODEL=$M OUTPUT=mean_correction_$TAG.csv $PY -u experiments/h3_repair/mean_correction.py
  ;;
*)
  echo "usage: sh run/xgb_real.sh h1|coverage|influence|prevalence|confirm|clip|wide|unit|mean" >&2
  exit 2
  ;;
esac

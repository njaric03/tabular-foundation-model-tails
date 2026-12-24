#!/bin/sh
# CatBoost through every measurement on real tables that has GBM rows, on the same grids:
# coverage, the dissociation, the natural extremes, the unit error and the mean correction.
# MODEL=CB is the fixed configuration, whose freMTPL2sev rows of clip_context_real.csv
# exist already; MODEL=CB-tuned runs those too. A tree has no ensemble, so n_est is 1 in
# every row. prevalence_models.csv is left out: its grid is part of the wide one, on an older
# freMTPL2sev. Four processes, each output with one writer; UNIT and WIDE limit the datasets.
#
#     sh run/catboost_real.sh
#     MODEL=CB-tuned TAG=catboost_tuned sh run/catboost_real.sh
set -x
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. TFM_STRICT=1
export N_EST=1
PY=${PY:-.venvs/tfm/Scripts/python.exe}
export MODEL=${MODEL:-CB}
export MODELS=$MODEL
TAG=${TAG:-catboost}
LOG=${LOG:-_lokalno/logs}
H1=experiments/h1_shape_vs_scale
H2=experiments/h2_leverage
H3=experiments/h3_repair
CONFIRM=${CONFIRM:-freMTPL2sev,beMTPL97,ausprivauto0405,norauto,AutoClaims}
UNIT=${UNIT:-freMTPL2sev,beMTPL97,ausprivauto0405,norauto,AutoClaims,MEPS_2016_TOTEXP,BlogFeedback}
COVER=${COVER:-freMTPL2sev,OnlineNewsPopularity,diamonds,particulate-matter-ukair-2017,Buzzinsocialmedia_Twitter,CPS1988,218_house_8L,superconduct,houses,house_16H}
DISS=${DISS:-OnlineNewsPopularity,diamonds,particulate-matter-ukair-2017,Buzzinsocialmedia_Twitter,CPS1988,218_house_8L,superconduct,houses,Allstate_Claims_Severity,house_16H}
WIDE=freMTPL2sev,Brazilian_houses,OnlineNewsPopularity,nyc-taxi-green-dec-2016,Job_Profitability,stock_fardamento02,Buzzinsocialmedia_Twitter,Airlines_DepDelay_10M,particulate-matter-ukair-2017
mkdir -p "$LOG"

one() {
  DATASETS=$COVER DOSES=0,100 SEEDS=3 OUTPUT=coverage_$TAG.csv \
    taskset -c 0 $PY -u $H1/empirical_coverage.py
  DATASETS=$DISS SEEDS=3 OUTPUT=dissociation_real_$TAG.csv \
    taskset -c 0 $PY -u $H1/dissociation_real.py
  SEEDS=10 OUTPUT=influence_real_$TAG.csv taskset -c 0 $PY -u $H2/influence_real.py
  if [ "$MODEL" = CB ]; then
    OUTPUT=mean_correction_$TAG.csv taskset -c 0 $PY -u $H3/mean_correction.py
  else
    OUTPUT=clip_context_real_$TAG.csv taskset -c 0 $PY -u $H3/clip_context_real.py
  fi
  VARIANTS=without_max,raw,clip_200 CLIP_C=200 DATASETS=Brazilian_houses,OnlineNewsPopularity \
    OUTPUT=clip_context_real_wide_$TAG.csv taskset -c 0 $PY -u $H3/clip_context_real.py
}

wide() {
  DATASETS=$WIDE N_PER_BIN=5 OUTPUT=prevalence_models_wide_$TAG.csv \
    taskset -c 1 $PY -u $H2/prevalence_models.py
}

confirm() {
  DATASETS=$CONFIRM REPEATS=20 N_FIT=2000 N_TEST=1000 CLIP_C=200 ARMS=raw,clip,log,cclip \
    OUTPUT=unit_error_confirm_$TAG.csv taskset -c 2 $PY -u $H3/unit_error_confirm.py
}

unit() {
  DATASETS=$UNIT REPEATS=10 N_FIT=2000 N_TEST=1000 \
    OUTPUT=unit_error_real_$TAG.csv taskset -c 3 $PY -u $H3/unit_error_real.py
}

for part in ${PARTS:-one wide confirm unit}; do
  $part > "$LOG/${part}_$TAG.log" 2>&1 &
done
wait

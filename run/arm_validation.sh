#!/bin/sh
# Choosing the arm by cross-validation inside the context (25.12.2026): arm_validation.py on the
# tables and contexts of run/arm_choice.sh. One part per call, each with its own output
# (rule 1). Predictions V1 to V6 are in PREREGISTRATION.md, verdicts from
# analysis/arm_validation.py.
#
#     sh run/arm_validation.sh test 1..5 MODEL
set -x
export OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
case "$1-$2" in
test-1) T="black_friday,564_fried,Parkinsons_Telemonitoring,year,BNG(stock)" ;;
test-2) T=colleges,superconduct,IEEE80211aa-GATS,dataset_sales,MiamiHousing2016 ;;
test-3) T=Bike_Sharing_Demand,sulfur,fifa,227_cpu_small,abalone ;;
test-4) T=503_wind,SAT11-HAND-runtime-regression,1199_BNG_echoMonths,house_sales,1193_BNG_lowbwt ;;
test-5) T=particulate-matter-ukair-2017,houses,NASA_PHM2008,kin8nm,BIAS_CORRECTION ;;
*)
  echo "usage: sh run/arm_validation.sh test 1..5 MODEL" >&2
  exit 2
  ;;
esac
DATASETS="$T" MODELS=$3 REPEATS=10 N_FIT=2000 N_TEST=1000 N_EST=1 FOLDS=3 \
  OUTPUT=arm_validation_$1_$3_$2.csv \
  ${PY:-.venvs/tfm/Scripts/python.exe} -u experiments/h3_repair/arm_validation.py

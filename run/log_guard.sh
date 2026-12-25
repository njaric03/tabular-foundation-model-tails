#!/bin/sh
# The log with a bound on its quantiles (25.12.2026): log_guard.py on the
# tables and contexts of run/arm_choice.sh. One part per call, each with its own output
# (rule 1). Predictions B1 to B4 are in PREREGISTRATION.md, verdicts from
# analysis/log_guard.py.
#
#     sh run/log_guard.sh dev 1..4       the 13 development tables: the pilot tables of
#                                        arm_choice.sh and the insurance tables, 5 repeats
#     sh run/log_guard.sh test 1..5      the 25 test tables, 10 repeats
set -x
export OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
case "$1-$2" in
dev-1) T=bank8FM,218_house_8L,freMTPL2sev ;;
dev-2) T=avocado_sales,elevators,beMTPL97 ;;
dev-3) T=medical_charges,visualizing_soil,ausprivauto0405,AutoClaims ;;
dev-4) T=SGEMM_GPU_kernel_performance,CPS1988,norauto ;;
test-1) T="black_friday,564_fried,Parkinsons_Telemonitoring,year,BNG(stock)" ;;
test-2) T=colleges,superconduct,IEEE80211aa-GATS,dataset_sales,MiamiHousing2016 ;;
test-3) T=Bike_Sharing_Demand,sulfur,fifa,227_cpu_small,abalone ;;
test-4) T=503_wind,SAT11-HAND-runtime-regression,1199_BNG_echoMonths,house_sales,1193_BNG_lowbwt ;;
test-5) T=particulate-matter-ukair-2017,houses,NASA_PHM2008,kin8nm,BIAS_CORRECTION ;;
*)
  echo "usage: sh run/log_guard.sh dev 1..4 | test 1..5" >&2
  exit 2
  ;;
esac
[ "$1" = dev ] && R=5 || R=10
DATASETS="$T" MODELS=TabICLv2 REPEATS=$R N_FIT=2000 N_TEST=1000 N_EST=1 \
  OUTPUT=log_guard_$1_$2.csv \
  ${PY:-.venvs/tfm/Scripts/python.exe} -u experiments/h3_repair/log_guard.py

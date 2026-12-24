#!/bin/sh
# The three arms the rule of transforms.choose picks from, on tables no repair was measured
# on before (24.12.2026): unit_error_confirm.py with raw, clip_200 and log, TabICLv2 and GBM
# at one member. One part per call, each with its own output (rule 1), so the parts run
# side by side at one thread each. The predictions are in PREREGISTRATION.md, the rule's
# choices and the verdicts come from analysis/arm_choice.py.
#
#     sh run/arm_choice.sh pilot 1..4     the eight development tables, 5 repeats
#     sh run/arm_choice.sh test 1..5      the 25 test tables, 10 repeats
#     sh run/arm_choice.sh gpu MODEL N    the 25 test tables on the GPU in float32, one
#                                         model at N members, one process
set -x
export OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
PY=${PY:-.venvs/tfm/bin/python}

ALL="black_friday,564_fried,Parkinsons_Telemonitoring,year,BNG(stock),colleges,superconduct"
ALL="$ALL,IEEE80211aa-GATS,dataset_sales,MiamiHousing2016,Bike_Sharing_Demand,sulfur,fifa"
ALL="$ALL,227_cpu_small,abalone,503_wind,SAT11-HAND-runtime-regression,1199_BNG_echoMonths"
ALL="$ALL,house_sales,1193_BNG_lowbwt,particulate-matter-ukair-2017,houses,NASA_PHM2008"
ALL="$ALL,kin8nm,BIAS_CORRECTION"
if [ "$1" = gpu ]; then
  # TabPFN maps bin borders outside the range of its inverse to NaN with a warning.
  unset TFM_STRICT
  export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
  export TABPFN_DEVICE=cuda TABPFN_PRECISION=fp32 TABICL_DEVICE=cuda TABICL_PRECISION=fp32
  DATASETS="$ALL" MODELS=$2 ARMS=raw,clip,log REPEATS=10 N_FIT=2000 N_TEST=1000 \
    N_EST=$3 CLIP_C=200 OUTPUT=arm_choice_test_$2_nest$3_gpu_fp32.csv \
    ${PY:-.venvs/tfm/Scripts/python.exe} -u experiments/h3_repair/unit_error_confirm.py
  exit
fi

case "$1-$2" in
pilot-1) T=bank8FM,218_house_8L ;;
pilot-2) T=avocado_sales,elevators ;;
pilot-3) T=medical_charges,visualizing_soil ;;
pilot-4) T=SGEMM_GPU_kernel_performance,CPS1988 ;;
test-1) T="black_friday,564_fried,Parkinsons_Telemonitoring,year,BNG(stock)" ;;
test-2) T=colleges,superconduct,IEEE80211aa-GATS,dataset_sales,MiamiHousing2016 ;;
test-3) T=Bike_Sharing_Demand,sulfur,fifa,227_cpu_small,abalone ;;
test-4) T=503_wind,SAT11-HAND-runtime-regression,1199_BNG_echoMonths,house_sales,1193_BNG_lowbwt ;;
test-5) T=particulate-matter-ukair-2017,houses,NASA_PHM2008,kin8nm,BIAS_CORRECTION ;;
*)
  echo "usage: sh run/arm_choice.sh pilot 1..4 | test 1..5" >&2
  exit 2
  ;;
esac
[ "$1" = pilot ] && R=5 || R=10
DATASETS="$T" MODELS=GBM,TabICLv2 ARMS=raw,clip,log REPEATS=$R N_FIT=2000 N_TEST=1000 \
  N_EST=1 CLIP_C=200 OUTPUT=arm_choice_$1_$2.csv \
  $PY -u experiments/h3_repair/unit_error_confirm.py

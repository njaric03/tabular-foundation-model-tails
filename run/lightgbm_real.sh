#!/bin/sh
# LightGBM on the real tables, with the sets and knobs of the GBM rows (24.12.2026). Four
# processes with one thread each, one output per process (rule 1), resumable. The three
# tables of prevalence_models.csv are cells of the wide sweep and are not run again. SKIP
# names tables that do not load, so no failed row blocks them later; run again without it
# to fill them in. The mean is measured for the fixed model only.
#
#     sh run/lightgbm_real.sh                               # LGBM, fixed settings
#     M=LGBM-tuned TAG=lgbm_tuned sh run/lightgbm_real.sh   # after tune_trees.py DATASETS=all
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TFM_STRICT=1
PY=${PY:-.venvs/tfm/Scripts/python.exe}
M=${M:-LGBM}
TAG=${TAG:-lgbm}
LOG=${LOG:-logs}
SKIP=${SKIP:-}
mkdir -p "$LOG"
H1=experiments/h1_shape_vs_scale H2=experiments/h2_leverage H3=experiments/h3_repair

sets() {  # sets <table> ...: the tables not in SKIP, comma-separated
  out=
  for t in "$@"; do
    case ",$SKIP," in *",$t,"*) ;; *) out=${out:+$out,}$t ;; esac
  done
  echo "$out"
}
job() {  # job <output stem> <script> KNOB=value ...
  out=$1 script=$2
  shift 2
  env "$@" OUTPUT="$out.csv" "$PY" -u "$script" > "$LOG/$out.log" 2>&1 || echo "FAILED $out"
}
H1_SETS="OnlineNewsPopularity diamonds particulate-matter-ukair-2017 \
Buzzinsocialmedia_Twitter CPS1988 218_house_8L superconduct houses house_16H"
CLAIMS="freMTPL2sev beMTPL97 ausprivauto0405 norauto AutoClaims"

{
  job influence_real_$TAG $H2/influence_real.py MODELS=$M N_EST=1 SEEDS=10
  job coverage_$TAG $H1/empirical_coverage.py MODELS=$M N_EST=1 SEEDS=3 DOSES=0,100 \
    DATASETS="$(sets freMTPL2sev $H1_SETS)"
} &
{
  job clip_context_real_$TAG $H3/clip_context_real.py MODELS=$M N_EST=1 CLIP_C=50,200
  job clip_context_real_wide_$TAG $H3/clip_context_real.py MODELS=$M N_EST=1 CLIP_C=200 \
    DATASETS=Brazilian_houses,OnlineNewsPopularity VARIANTS=without_max,raw,clip_200
  job dissociation_real_$TAG $H1/dissociation_real.py MODELS=$M N_EST=1 SEEDS=3 \
    DATASETS="$(sets $H1_SETS Allstate_Claims_Severity)"
  [ "$M" = LGBM ] && job mean_correction_$TAG $H3/mean_correction.py MODEL=$M N_EST=1
} &
{
  job unit_error_confirm_$TAG $H3/unit_error_confirm.py MODELS=$M N_EST=1 REPEATS=20 \
    N_FIT=2000 N_TEST=1000 CLIP_C=200 ARMS=raw,clip,log,cclip DATASETS="$(sets $CLAIMS)"
  job unit_error_real_$TAG $H3/unit_error_real.py MODELS=$M N_EST=1 REPEATS=10 \
    N_FIT=2000 N_TEST=1000 DATASETS="$(sets $CLAIMS MEPS_2016_TOTEXP BlogFeedback)"
} &
job prevalence_models_wide_$TAG $H2/prevalence_models.py MODELS=$M N_EST=1 N_PER_BIN=5 \
  DATASETS=freMTPL2sev,Brazilian_houses,OnlineNewsPopularity,nyc-taxi-green-dec-2016,\
Job_Profitability,stock_fardamento02,Buzzinsocialmedia_Twitter,Airlines_DepDelay_10M,\
particulate-matter-ukair-2017 &
wait

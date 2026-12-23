#!/bin/sh
# LightGBM, a fourth tree control, on the generator experiments that have GBM rows, with the
# knobs of those rows (22.12.2026). Four processes with one thread each, one output per
# process (rule 1). Needs lightgbm 4.7.0, which requirements/tfm.txt pins. Minutes on CPU.
#
#     sh run/lightgbm.sh                               # LGBM, fixed settings
#     M=LGBM-tuned TAG=lgbm_tuned sh run/lightgbm.sh   # tuned per generator setting
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-.venvs/tfm/Scripts/python.exe}
M=${M:-LGBM}
TAG=${TAG:-lgbm}
LOG=${LOG:-logs}
mkdir -p "$LOG"
H1=experiments/h1_shape_vs_scale H2=experiments/h2_leverage H3=experiments/h3_repair

job() {  # job <output stem> <script> KNOB=value ...
  out=$1 script=$2
  shift 2
  env "$@" OUTPUT="$out.csv" "$PY" -u "$script" > "$LOG/$out.log" 2>&1 || echo "FAILED $out"
}
INF="MODELS=$M N_EST=1 SEEDS=5 DOSE_MODE=sd"
SEG="MODELS=$M N_EST=1 SEEDS=20 XI=0.7 SD_SHIFTS=1,20 CLIP_C=200 N_TRAIN=2000 N_TEST=5000"

{
  job shape_of_x_$TAG $H1/shape_of_x.py MODELS=$M N_EST=1 SEEDS=20 N_TRAIN=2000
  job scale_of_x_$TAG $H1/scale_of_x.py MODELS=$M N_EST=1 SEEDS=20 N_TRAIN=2000
  job recalibration_$TAG $H3/recalibration.py $SEG N_CALIB=2000
} &
{
  job influence_$TAG $H2/influence.py MODELS=$M N_EST=1 SEEDS=5 DOSE_MODE=max \
    DOSES=1,3,10,100 XI=0.3,0.7 POSITION=centre N_TRAIN=2000
  for P in centre edge random; do
    job influence_sd_pos_${P}_$TAG $H2/influence.py $INF DOSES=2,4,10,20,50 XI=0.3,0.7 \
      POSITION=$P N_TRAIN=2000
  done
  job influence_sd_n10k_$TAG $H2/influence.py $INF DOSES=4,20 XI=0.7 POSITION=centre \
    N_TRAIN=10000
} &
job legit_segment_$TAG $H3/legit_segment.py $SEG ARMS=raw,clip,log,cclip &
job clip_context_dose_$TAG $H3/clip_context.py MODEL=$M N_EST=1 SEEDS=20 XI=0.7,0.9 \
  SD_SHIFTS=1,4,20,50 CLIP_C=200 ARMS=raw,clip,log N_TRAIN=2000 N_TEST=900 &
wait

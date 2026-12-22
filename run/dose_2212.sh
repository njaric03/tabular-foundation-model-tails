#!/bin/sh
# The dose curve of clip_context.py for TabICLv2 at one and eight members, and raw only for
# TabPFN-V3 under tabpfn 10.0.0 (22.12.2026). Rules C1 to C5 and V1 to V3 in
# docs/predictions_2212.md, verdicts from analysis/dose_2212.py. The parts write different files
# and run side by side (rule 1). CPU only.
#
#     PY=<venv>/bin/python sh run/dose_2212.sh tabicl|tabpfn10|tabpfn84
set -x
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
C="XI=0.7,0.9 SEEDS=20 SD_SHIFTS=1,4,20,50 N_TRAIN=2000 N_TEST=900 CLIP_C=200"
S=experiments/h3_repair/clip_context.py
for N in 1 8; do
  case "$1" in
  tabicl) env $C ARMS=raw,clip,log MODEL=TabICLv2 N_EST=$N \
    OUTPUT=clip_context_dose_tabicl_nest$N.csv $PY -u $S ;;
  tabpfn10) env $C ARMS=raw MODEL=TabPFN-V3 N_EST=$N \
    OUTPUT=clip_context_dose_v3_tabpfn10_nest$N.csv $PY -u $S ;;
  tabpfn84) # the control on the same machine, after V1 failed at one member
    env $C ARMS=raw MODEL=TabPFN-V3 N_EST=$N \
    OUTPUT=clip_context_dose_v3_tabpfn84_nest$N.csv $PY -u $S ;;
  esac
done

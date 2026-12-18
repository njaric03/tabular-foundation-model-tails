#!/bin/sh
# The models TabArena added between 28.9 and 17.11.2026 (v0.1.9.21) that publish quantiles
# and open weights, through the same measurements as LimiX-2 and Causilo in
# run/new_models.sh, plus the dose curve of run/dose_ensemble.sh at one and eight members.
# Kumo-Tabular averages its members with a 20% trimmed mean, TabAbax with a plain one, so
# the eight-member curve asks whether trimming damps the leverage row. Both run on CPU.
# Causilo 1.5 replaces 1.0.3 under its own name. No prediction is recorded for any of them.
#
#     sh run/models_2612.sh kumo
#     sh run/models_2612.sh tababax
#     sh run/models_2612.sh causilo15
#     sh run/models_2612.sh tabpfn4
#     sh run/models_2612.sh tabldm
#
# TabPFN-4 runs on Prior Labs' servers through tabpfn-client (.venvs/tabpfn4), after
# tabpfn_client.init() stored the login; it gets the dose curve on the generator only.
# Xiaomi-TabLDM (added 17.12.2026) has been on TabArena since September and was missed in
# the December pass; it runs as Kumo-Tabular does, on CPU, in .venvs/tabldm, with
# Xiaomi-TabLDM 0.1.0 from git commit 13cc68eb. Its weights are public on the Hub.
set -x
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
COMMON="XI=0.7,0.9 SEEDS=20 N_TRAIN=2000 N_TEST=900 CLIP_C=200 ARMS=raw,clip,log"

dose() {
  for N in 1 8; do
    env $COMMON MODEL=$1 SD_SHIFTS=1,4,20,50 N_EST=$N \
      OUTPUT=clip_context_dose_$2_nest$N.csv $PY -u experiments/h3_repair/clip_context.py
  done
}

case "$1" in
kumo)
  PY=${PY:-.venvs/kumo/Scripts/python.exe}
  dose Kumo-Tabular kumo
  PY=$PY MODELS=Kumo-Tabular TAG=kumo sh run/new_models.sh
  ;;
tababax)
  PY=${PY:-.venvs/tababax/Scripts/python.exe}
  dose TabAbax tababax
  PY=$PY MODELS=TabAbax TAG=tababax sh run/new_models.sh
  ;;
tabldm)
  PY=${PY:-.venvs/tabldm/Scripts/python.exe}
  dose Xiaomi-TabLDM tabldm
  PY=$PY MODELS=Xiaomi-TabLDM TAG=tabldm sh run/new_models.sh
  ;;
causilo15)
  PY=${PY:-.venvs/causilo15/Scripts/python.exe}
  PY=$PY MODELS=Causilo-1.5 TAG=causilo15 sh run/new_models.sh
  ;;
tabpfn4)
  # 12,000 credits per call regardless of members, monthly limit 5M: eight members
  # only and no log arm, 320 calls (chosen 6.12.2026).
  PY=${PY:-.venvs/tabpfn4/Scripts/python.exe}
  XI=0.7,0.9 SEEDS=20 N_TRAIN=2000 N_TEST=900 CLIP_C=200 ARMS=raw,clip MODEL=TabPFN-4 \
    SD_SHIFTS=1,4,20,50 N_EST=8 OUTPUT=clip_context_dose_tabpfn4_nest8.csv \
    $PY -u experiments/h3_repair/clip_context.py
  ;;
*)
  echo "usage: sh run/models_2612.sh kumo|tababax|tabldm|causilo15|tabpfn4" >&2
  exit 2
  ;;
esac

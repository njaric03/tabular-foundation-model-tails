#!/bin/sh
# Freeze every virtualenv in .venvs/ into requirements/<env>.txt. Part two is a claim about
# what specific package versions do to the target, and results/provenance.csv records the
# versions per row; this is the full set to reinstall. Missing environments are skipped.
#
#     sh run/freeze_envs.sh
set -e
mkdir -p requirements

freeze() {
  name=$1; py=.venvs/$1/Scripts/python.exe
  if [ -x "$py" ]; then
    "$py" -m pip freeze > "requirements/$name.txt"
    echo "wrote requirements/$name.txt"
  else
    echo "skipped $name: no interpreter at $py"
  fi
}

for env in tfm tfm9 tfm9cu tfmp tabfm tabdpt data limix laya kumo tababax tabldm \
           causilo15 tabpfn4; do
  freeze "$env"
done

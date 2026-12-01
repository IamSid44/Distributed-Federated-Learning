#!/usr/bin/env bash
# Provenance reruns (1 Dec 2026): the MNIST specification experiments E1-E4 and E6 and the E9 gradient
# inversion, whose raw runs were not archived, rerun on the final code (all emulation, small).
# Every run mirrors its metrics to W&B when DFL_WANDB=1 (needs `wandb login` on this machine).
#
#   PY=/path/to/python LANES=8 bash scripts/server/provenance_reruns.sh      # from the repo root
#
# Lanes share the grids through claim files (dfl.grid --claim), alternating over the visible GPUs.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
LANES=${LANES:-8}
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')}  # MIG lines are not GPUs
NGPU=$(( NGPU > 0 ? NGPU : 1 ))
export DFL_WANDB=${DFL_WANDB:-1} DFL_WANDB_PROJECT=${DFL_WANDB_PROJECT:-dfl-final} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p runs/_logs
echo "$(date) start: lanes=$LANES gpus=$NGPU" | tee runs/_logs/provenance.log

CUDA_VISIBLE_DEVICES=0 "$PY" -m dfl.exp E1 --no-plot > runs/_logs/e1.log 2>&1 &
CUDA_VISIBLE_DEVICES=$(( 1 % NGPU )) "$PY" -m dfl.exp E9 --variant inversion --no-plot > runs/_logs/e9inv.log 2>&1 &
for i in $(seq 0 $(( LANES - 1 ))); do
  (
    for g in e2 e3 e4 e6; do
      CUDA_VISIBLE_DEVICES=$(( i % NGPU )) "$PY" -m dfl.grid "experiments/$g/grid.yaml" --claim
    done
  ) > "runs/_logs/grid_$i.log" 2>&1 &
done
wait
echo "$(date) done" | tee -a runs/_logs/provenance.log

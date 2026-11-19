#!/bin/bash
# Second batch on the GPU server: every emulation grid (CIFAR, FEMNIST, gossip, and the MNIST reruns), shared by
# grid workers through claim files (scripts/server/workqueue.py), plus one process for the non-grid steps and
# the E10 FedLoRA queue on GPU 1 after the E10 smokes. Same tmux/log conventions as gpu_batch1.sh.
# Commands must not contain quotes (they go through two shells).
#   bash scripts/server/gpu_batch2.sh
#   ONLY="q0a e10" bash scripts/server/gpu_batch2.sh     # (re)start only these windows
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${VENV:-$REPO/../.venv}
LOG=$REPO/runs/_logs
mkdir -p "$LOG"
tmux has-session -t dfl 2>/dev/null || tmux new-session -d -s dfl -n main

job() {  # job <window> <gpu> <command...>
    local win=$1 gpu=$2; shift 2
    if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $win "* ]]; then return 0; fi
    local cmd="cd $REPO && source $VENV/bin/activate && export PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DFL_GPU_MIN_FREE_GB=${DFL_GPU_MIN_FREE_GB:-16} DFL_GPU_YIELD_FILE=$REPO/runs/_claims/reserve_gpu$gpu && \
( $* ) 2>&1 | tee $LOG/$win.log; echo \${PIPESTATUS[0]} > $LOG/$win.done"
    tmux new-window -d -t dfl -n "$win" "bash -lc '$cmd; exec bash'"
}
wait_for() { echo "until [ -f $LOG/$1.done ]; do sleep 20; done"; }

# priority order: E1-E4 and E9 first (needed for the report), then compression, E6, gossip, E8, MNIST reruns
SPECS="E1:cifar E1:femnist E2:cifar E3:cifar E4:cifar E9:cifar E13:cifar E13:gossip E6:cifar E14:topo E14:crash \
E14:churn E8:cifar E8:mnist E11:default E13:mnist"
W=scripts/server/workqueue.py
for w in q0a q0b q0c q0d; do job $w 0 "python -u $W grids $SPECS"; sleep 2; done
for w in q1a q1b q1c; do job $w 1 "python -u $W grids $SPECS"; sleep 2; done
job singles "" "python -u $W singles $SPECS"

# Added later (start with ONLY="q1d shadow"): E9 on MNIST, which the first SPECS missed; the worker then helps
# with the rest. Shadow-model MIA once both E9 grids are complete.
job q1d 1 "python -u $W grids E9:mnist $SPECS"
job shadow 1 "until ! python -m dfl.grid experiments/e9/cifar_grid.yaml --list | grep -q todo && \
! python -m dfl.grid experiments/e9/grid.yaml --list | grep -q todo; do sleep 300; done; \
python -u -m dfl.privacy.shadow --prefix cifar_e9 --lr 0.05 && python -u -m dfl.privacy.shadow --prefix e9"

# E10 on GPU 1, one variant after the other, after the smokes passed
job e10 1 "$(wait_for e10smoke) && python -u -m dfl.exp E10 --variant sweep_0.5b --no-plot && \
python -u -m dfl.exp E10 --variant flat --no-plot && python -u -m dfl.exp E10 --variant deploy --no-plot && \
python -u -m dfl.exp E10 --variant headline_1.5b --no-plot"

tmux list-windows -t dfl -F '#I #W'

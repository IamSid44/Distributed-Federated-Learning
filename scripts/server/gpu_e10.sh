#!/bin/bash
# E10 on both GPUs, one LLM lane per GPU (both GPUs are shared: another user's vLLM holds ~60 GB of GPU 0, and
# GPU 1 gives us one 48 GB MIG slice), next to the grid workers. Lanes share entries via scripts/server/e10_lane.sh.
#   e10h (GPU 0): the 1.5B headline (3 seeds), then helps with the sweep and the flat grid
#   e10s (GPU 1): waits for the old sequential e10 window's sweep entry to finish, then the 0.5B sweep, the flat grid,
#                 then the deployed FedLoRA pair
# More headline lanes can be added once the grids free GPU 0:  ONLY="e10h2" bash scripts/server/gpu_e10.sh
# Same tmux/log conventions as gpu_batch1.sh. Commands must not contain single quotes (they go through two shells).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${VENV:-$REPO/../.venv}
LOG=$REPO/runs/_logs
mkdir -p "$LOG"
tmux has-session -t dfl 2>/dev/null || tmux new-session -d -s dfl -n main

job() {  # job <window> <gpu> <command...>
    local win=$1 gpu=$2; shift 2
    if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $win "* ]]; then return 0; fi
    local cmd="cd $REPO && source $VENV/bin/activate && export PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True E10_MIN_FREE_GB=${E10_MIN_FREE_GB:-26} E10_RESERVE_FILE=$REPO/runs/_claims/reserve_gpu$gpu && \
( $* ) 2>&1 | tee $LOG/$win.log; echo \${PIPESTATUS[0]} > $LOG/$win.done"
    tmux new-window -d -t dfl -n "$win" "bash -lc '$cmd; exec bash'"
}

L=scripts/server/e10_lane.sh
S=dfl.fedlora.run:experiments/e10/sweep_0.5b.yaml
F=dfl.fedlora.run_flat:experiments/e10/flat_grid.yaml
H=dfl.fedlora.run:experiments/e10/headline_1.5b.yaml
job e10h 0 "bash $L $H $S $F"
job e10s 1 "until python -m dfl.fedlora.run --grid experiments/e10/sweep_0.5b.yaml --list | head -1 | grep -q done; do sleep 30; done; sleep 20; bash $L $S $F $H && python -u -m dfl.exp E10 --variant deploy --no-plot"
if [ -n "${ONLY:-}" ]; then job e10h2 0 "bash $L $H $S $F"; fi
# demo act 6 (deployed FedLoRA through the demo driver), on GPU 1 once lane e10s is done:  ONLY="act6" ...
if [ -n "${ONLY:-}" ]; then job act6 1 "until [ -f $LOG/e10s.done ]; do sleep 60; done; python -u scripts/demo/demo.py act6 --no-pause --no-browser --no-dashboard"; fi
# the deployed FedLoRA pair on its own (after act 6, so the two deployments do not share GPU 1):  ONLY="e10dep" ...
if [ -n "${ONLY:-}" ]; then job e10dep 1 "until [ -f $LOG/act6.done ]; do sleep 60; done; python -u -m dfl.exp E10 --variant deploy --no-plot"; fi
# the 1.5B headline with early stopping on a validation split (headline_1.5b_es.yaml), one lane per GPU; full
# fine-tuning peaks at 40 GB, so give the lanes room:  ONLY="e10hv0 e10hv1" E10_MIN_FREE_GB=42 bash scripts/server/gpu_e10.sh
HV=dfl.fedlora.run:experiments/e10/headline_1.5b_es.yaml
if [ -n "${ONLY:-}" ]; then job e10hv0 0 "bash $L $HV"; job e10hv1 1 "bash $L $HV"; fi
tmux list-windows -t dfl -F '#I #W' | grep e10

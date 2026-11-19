#!/bin/bash
# First batch on the GPU server: data + model prefetch, CIFAR pilots, Raft 10k simulation, E10 smokes.
# Commands must not contain quotes (they go through two shells).
# One tmux window per job in session `dfl`; every job tees to runs/_logs/<window>.log and leaves
# runs/_logs/<window>.done (exit code inside) when it ends. Watch read-only: tmux attach -r -t dfl
#   bash scripts/server/gpu_batch1.sh
#   ONLY="data pilot0a" bash scripts/server/gpu_batch1.sh     # (re)start only these windows
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${VENV:-$REPO/../.venv}
LOG=$REPO/runs/_logs
mkdir -p "$LOG"
tmux has-session -t dfl 2>/dev/null || tmux new-session -d -s dfl -n main

job() {  # job <window> <gpu> <command...>
    local win=$1 gpu=$2; shift 2
    if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $win "* ]]; then return 0; fi
    local cmd="cd $REPO && source $VENV/bin/activate && export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 && \
( $* ) 2>&1 | tee $LOG/$win.log; echo \${PIPESTATUS[0]} > $LOG/$win.done"
    tmux new-window -d -t dfl -n "$win" "bash -lc '$cmd; exec bash'"
}
wait_for() { echo "until [ -f $LOG/$1.done ]; do sleep 20; done"; }

# 1. datasets into $REPO/datasets (CIFAR-10 ~0.2 GB, FEMNIST ~1 GB decoded)
job data "" "python -u scripts/server/prep_data.py"

# 2. models + Dolly + text domains into the shared HF cache (HF_HOME); only missing files are fetched
job hf "" "python -u -m dfl.fedlora.run --grid experiments/e10/sweep_0.5b.yaml --prefetch && \
python -u -m dfl.fedlora.run --grid experiments/e10/headline_1.5b.yaml --prefetch && \
python -u -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml --prefetch && \
python -u -m dfl.fedlora.run_flat --config experiments/e10/deploy_smoke.yaml --prefetch"

# 3. CIFAR pilots: three workers share both pilot grids through claim files (2 on GPU 0, 1 on GPU 1)
P="$(wait_for data) && python -u -m dfl.grid experiments/pilot/cifar_lr.yaml --claim && \
python -u -m dfl.grid experiments/pilot/cifar_dp_clip.yaml --claim"
job pilot0a 0 "$P"
job pilot0b 0 "sleep 30 && $P"
job pilot1 1 "sleep 60 && $P"

# 4. Raft randomized simulation: 10k seeds on 3 replicas, then 2k seeds on 5 replicas (CPU, 24 workers)
job raft "" "python -u -m dfl.raft.sim --seeds 10000 --nodes 3 --workers 24 && \
python -u -m dfl.raft.sim --seeds 2000 --nodes 5 --workers 24"

# 5. E10 smokes after the prefetch: Dolly emulation smoke (GPU 1), deployed FedLoRA + its emulated twin + bit check
job e10smoke 1 "$(wait_for hf) && python -u -m dfl.fedlora.run --config experiments/e10/smoke.yaml && \
python -u -m dfl.fedlora.run_flat --config experiments/e10/deploy_smoke.yaml && \
python -u -m dfl.deploy.local --config experiments/e10/deploy_smoke.yaml && \
python -u analysis/e10.py deployed --name e10dep_smoke"

tmux list-windows -t dfl

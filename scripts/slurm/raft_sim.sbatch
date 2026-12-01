#!/bin/bash
# Raft randomized simulation (dfl.raft.sim): many seeds, checks the safety invariants after every flush.
#
#   TOTAL=10000 sbatch scripts/slurm/raft_sim.sbatch                      # one node, 10k seeds
#   TOTAL=10000 NODES=3 sbatch --array=0-7 scripts/slurm/raft_sim.sbatch  # 8 tasks of 1250 seeds each
#   TOTAL=2000 NODES=5 sbatch scripts/slurm/raft_sim.sbatch               # 5-replica clusters
# Task i of n takes seeds [i*ceil(TOTAL/n), ...). Every task writes its own summary to the log; the job
# exits non-zero if any seed violated an invariant (the failing seeds are printed: replay one with
#   python -m dfl.raft.sim --first <seed> --seeds 1 -v ).
# Pure Python, CPU only: use all cores of one node per task (dfl.raft.sim --workers).
#SBATCH --job-name=raft-sim
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/raft_sim_%A_%a.out
##SBATCH --partition=CHANGE_ME

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

TOTAL=${TOTAL:-10000}
NODES=${NODES:-3}
DURATION_MS=${DURATION_MS:-20000}
I=${SLURM_ARRAY_TASK_ID:-0}
N=${SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
PER=$(( (TOTAL + N - 1) / N ))
FIRST=$(( I * PER ))
COUNT=$(( TOTAL - FIRST < PER ? TOTAL - FIRST : PER ))
if [ "$COUNT" -le 0 ]; then echo "nothing to do for task $I/$N"; exit 0; fi
echo "host=$(hostname) task=$I/$N nodes=$NODES seeds=[$FIRST, $((FIRST + COUNT))) duration_ms=$DURATION_MS"
python -u -m dfl.raft.sim --seeds "$COUNT" --first "$FIRST" --nodes "$NODES" \
    --duration-ms "$DURATION_MS" --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --out "runs/raft_sim/${SLURM_JOB_ID:-local}_${I}of${N}_n${NODES}.json"

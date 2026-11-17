#!/bin/bash
# One shard of a dfl.grid file per array task (emulation, gossip and unlearning grids).
#
#   sbatch --array=0-1 --gres=gpu:1 scripts/slurm/array_grid.sbatch experiments/e8/cifar_grid.yaml   # GPU: 2 shards
#   sbatch --array=0-7 scripts/slurm/array_grid.sbatch experiments/e4/grid.yaml                      # CPU: 8 shards
#   sbatch --array=0-3 scripts/slurm/array_grid.sbatch experiments/e12/grid.yaml --runner unlearning
#   sbatch --array=0-5 scripts/slurm/array_grid.sbatch experiments/e14/topo.yaml --runner gossip
# Extra arguments after the grid go to dfl.grid (--runner, --seeds, --only). `python -m dfl.exp E8 --variant cifar
# --backend slurm` prints these commands for you.
#
# Task i of an array of n tasks runs shard i/n: runs i, i+n, i+2n, ... of the grid's fixed order, so the shards
# partition the grid. Finished runs are skipped, so resubmitting the same array resumes after a failure. To
# re-run only some tasks give the array size explicitly:  SHARDS=8 sbatch --array=3,5 ...
# `python -m dfl.grid <grid> --list --shard i/n` shows what a task will do.
#
# Partition/account: set them here or on the command line (sbatch -p <partition> -A <account>). `sinfo -s` lists
# partitions. GPU grids need --gres=gpu:1 (some clusters want gpu:<type>:1); CPU grids need nothing.
#SBATCH --job-name=grid
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/grid_%A_%a.out
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME

set -euo pipefail
GRID=${1:?usage: sbatch --array=0-N scripts/slurm/array_grid.sbatch <grid.yaml> [dfl.grid options]}
shift

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi   # adjust to your environment

# One BLAS/OpenMP thread pool per task, sized to the allocation.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8

I=${SLURM_ARRAY_TASK_ID:?submit as an array job (--array=0-N)}
N=${SHARDS:-${SLURM_ARRAY_TASK_COUNT:?}}
echo "host=$(hostname) shard=$I/$N grid=$GRID args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
python -u -m dfl.grid "$GRID" --shard "$I/$N" "$@"

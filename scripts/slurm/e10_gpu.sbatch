#!/bin/bash
# E10 federated LoRA on the GPU cluster: one grid entry per array task, one GPU per task.
#
# Once, on the LOGIN node (compute nodes are offline), fill the shared Hugging Face cache:
#   export HF_HOME=/shared/$USER/hf            # any directory the compute nodes can read
#   python -m dfl.fedlora.run --grid experiments/e10/sweep_0.5b.yaml --prefetch
#   python -m dfl.fedlora.run --grid experiments/e10/headline_1.5b.yaml --prefetch
# Then see the array indices and submit:
#   python -m dfl.fedlora.run --grid experiments/e10/sweep_0.5b.yaml --list
#   sbatch --array=0-9  scripts/slurm/e10_gpu.sbatch experiments/e10/sweep_0.5b.yaml
#   sbatch --array=0-14 scripts/slurm/e10_gpu.sbatch experiments/e10/headline_1.5b.yaml
# With two GPUs, add %2 to the array range (e.g. --array=0-9%2) so at most two tasks run at once.
# Finished entries are skipped, so resubmitting the same array resumes a partly done grid.
#
# Set the partition/account for your cluster here or on the sbatch command line
# (sbatch -p <partition> -A <account> ...). `sinfo -s` lists partitions; `sacctmgr show assoc user=$USER`
# lists accounts. Some clusters want --gres=gpu:<type>:1 (e.g. gpu:rtx_pro_6000:1) instead of gpu:1.
#SBATCH --job-name=e10
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/e10_%A_%a.out
##SBATCH --partition=gpu
##SBATCH --account=CHANGE_ME

set -euo pipefail
GRID=${1:?usage: sbatch --array=0-N scripts/slurm/e10_gpu.sbatch <grid.yaml> [key=value ...]}
shift

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
# Activate the project environment (venv or conda); adjust to your setup.
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=1               # compute nodes have no internet: read only from the cache
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID:-none} grid=$GRID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m dfl.fedlora.run --grid "$GRID" --index "${SLURM_ARRAY_TASK_ID:?submit as an array job}" "$@"

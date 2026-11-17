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
# Deployed-FedLoRA path (fedlora.deploy.*, own LoRA on 6 streamed text domains, dfl.fedlora.run_flat):
#   python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml --prefetch          # login node
#   python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml --list
#   sbatch --array=0-17 scripts/slurm/e10_gpu.sbatch experiments/e10/flat_grid.yaml    # runner picked from the file
# Deployed run on ONE GPU node, no array: 3 Raft coordinators, 2 blob nodes and 4 client processes as
# local processes over gRPC; the clients take turns on the GPU under dfl.common.gpulock (each round
# trains in a short-lived child process, so idle clients hold no GPU memory) and the coordinators
# never load the LLM. Then the emulated twin of the same config and the bit-identity check:
#   python -m dfl.fedlora.run_flat --config experiments/e10/deploy.yaml --prefetch           # login node
#   sbatch --export=ALL,E10_MODE=deploy scripts/slurm/e10_gpu.sbatch experiments/e10/deploy.yaml
# which runs
#   python -m dfl.deploy.local --config experiments/e10/deploy.yaml --replicas 3 --timeout 21600
#   python -m dfl.fedlora.run_flat --config experiments/e10/deploy.yaml
#   python analysis/e10.py deployed --name e10dep     # per-domain perplexity + identical_to_emulation
# Smoke test of that path (tiny random Qwen2, synthetic domains, CPU or GPU, minutes):
#   E10_MODE=deploy bash scripts/slurm/e10_gpu.sbatch experiments/e10/deploy_smoke.yaml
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
GRID=${1:?usage: sbatch --array=0-N scripts/slurm/e10_gpu.sbatch <grid.yaml|config.yaml> [key=value ...]}
shift
MODE=${E10_MODE:-grid}                 # grid (array task) | deploy (one deployed run + emulated twin)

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
if [ "$MODE" = deploy ]; then
  NAME=$(python -c "import sys; from dfl.config import load_config; print(load_config(sys.argv[1])['name'])" "$GRID")
  python -m dfl.deploy.local --config "$GRID" --replicas 3 --timeout "${E10_TIMEOUT:-21600}" "$@"
  python -m dfl.fedlora.run_flat --config "$GRID" "$@"
  python analysis/e10.py deployed --name "$NAME"
  exit 0
fi
# Grids over fedlora.deploy.* keys run dfl.fedlora.run_flat; the Dolly grids dfl.fedlora.run.
RUNNER=dfl.fedlora.run
if grep -q "fedlora\.deploy\." "$GRID"; then RUNNER=dfl.fedlora.run_flat; fi
python -m "$RUNNER" --grid "$GRID" --index "${SLURM_ARRAY_TASK_ID:?submit as an array job}" "$@"

#!/bin/bash
# E7 SecAgg / SecAgg+ / plain cost benchmark at large group sizes (dfl.secagg.bench), one n per array task.
#
#   NS="10 20 50 100 200 500 1000" sbatch --array=0-6 scripts/slurm/bench.sbatch \
#       --classic --plus --plain --d 100000 --drop 0 0.1 0.2 --reps 1
#   sbatch scripts/slurm/bench.sbatch --classic --plus --plain --d 1663370 --drop 0 0.1 0.2 0.3 --reps 2
# Without --array and NS the defaults below run in one job. With an array, task i benchmarks the i-th value of
# NS only (n = 1000 dominates the cost, so it gets its own task); every task writes its own
# runs/<stamp>_e7_secagg_bench/results.json and analysis/e7.py merges all of them. Arguments after the script
# go to dfl.secagg.bench (do not pass --n: NS sets it). `python -m dfl.exp E7 --variant large --backend slurm`
# prints this command.
# CPU only. Classic SecAgg stops at --classic-max-n (default 200): its cost grows as n^2 per round.
#SBATCH --job-name=e7-bench
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e7_bench_%A_%a.out
##SBATCH --partition=CHANGE_ME

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

read -r -a NS_ALL <<< "${NS:-10 20 50 100 200 500 1000}"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    NS_RUN=("${NS_ALL[$SLURM_ARRAY_TASK_ID]:?array index beyond NS}")
else
    NS_RUN=("${NS_ALL[@]}")
fi
ARGS=("$@")
if [ ${#ARGS[@]} -eq 0 ]; then
    ARGS=(--classic --plus --plain --d 100000 --drop 0 0.1 0.2 --reps 1)
fi
echo "host=$(hostname) n=${NS_RUN[*]} args=${ARGS[*]}"
python -u -m dfl.secagg.bench "${ARGS[@]}" --n "${NS_RUN[@]}"

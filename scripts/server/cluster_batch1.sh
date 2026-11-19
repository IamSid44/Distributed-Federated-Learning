#!/bin/bash
# CPU cluster (SLURM, partition debug), batch 1: every deployed experiment except E10 (GPU server).
# Run from ~/dfl on the login node; it only submits (sbatch), nothing runs here. Every job id is appended to
# runs/_slurm/jobs.tsv (id, name, what) for tracking:  squeue -u $USER ; column -t runs/_slurm/jobs.tsv
#   bash scripts/server/cluster_batch1.sh
# Shared, busy nodes: no --exclusive, modest CPU/memory requests, fewest nodes that still give the
# experiment its meaning (3 for the chaos scenarios: one coordinator replica per machine).
set -euo pipefail
cd ~/dfl
source env.sh
mkdir -p runs/_slurm runs/_plans logs
J=runs/_slurm/jobs.tsv
O=runs/_slurm/%x-%j.out

sub() {  # sub <what> <sbatch args...>   -> prints the job id
    local what=$1; shift
    local id
    id=$(sbatch --parsable "$@")
    printf '%s\t%s\t%s\n' "$id" "$(date '+%F %T')" "$what" >> "$J"
    echo "$id"
}

# E5 failpoint sweep: leader killed in every round phase, plain and SecAgg (80 runs, one node, sequential)
sub "E5 failpoints (80 runs)" --job-name=e5-failpoints --cpus-per-task=16 --mem=24G --time=24:00:00 --output=$O \
    --wrap "python -u -m dfl.deploy.experiments e5 --trials 5 --modes plain secagg"

# E5 chaos scenarios, 3 nodes each
CHAOS=()
for sc in leader_kill partition_leader slow_links client_churn; do
    CHAOS+=("$(CONFIG=experiments/e5/base.yaml SCENARIO=experiments/chaos/$sc.yaml \
        OVERRIDES="name=e5_chaos_$sc rounds=10 clients.n=8" TIMEOUT=3000 \
        sub "E5 chaos $sc (3 nodes)" --job-name=e5-chaos-$sc --nodes=3 --time=01:00:00 scripts/slurm/deploy.sbatch)")
done

# E0 emulation == deployment (3 seeds) and E11 deployed sync vs async FedBuff (3 seeds x 2 modes), one node each
sub "E0 equivalence (3 seeds)" --job-name=e0 --cpus-per-task=16 --mem=24G --time=12:00:00 --output=$O \
    --wrap "python -u -m dfl.deploy.experiments e0 --seeds 0 1 2"
sub "E11 deployed FedBuff (6 runs)" --job-name=e11-deploy --cpus-per-task=16 --mem=24G --time=12:00:00 --output=$O \
    --wrap "python -u -m dfl.deploy.experiments e11 --seeds 0 1 2"

# E7 SecAgg cost: model-sized vectors (n 5..40) and large groups (n 10..1000), one n per array task
NS="5 10 20 40" sub "E7 default (n 5-40)" --job-name=e7 --array=0-3 --mem=16G scripts/slurm/bench.sbatch \
    --classic --plus --plain --d 1663370 --drop 0 0.1 0.2 0.3 --reps 2
NS="10 20 50 100 200 500 1000" sub "E7 large (n 10-1000)" --job-name=e7-large --array=0-6 --mem=16G \
    scripts/slurm/bench.sbatch --classic --plus --plain --d 100000 --drop 0 0.1 0.2 --reps 1

# CIFAR-10 cache for the integration run (download + decode once, on a compute node)
PREP=$(sub "CIFAR-10 cache" --job-name=prep-cifar --cpus-per-task=2 --mem=8G --time=01:00:00 --output=$O \
    --wrap "python -u scripts/server/prep_data.py cifar10")

# 200-round CIFAR integration run under mixed chaos with SecAgg+, after the chaos scenarios passed
DEP="afterok:$PREP:$(IFS=:; echo "${CHAOS[*]}")"
CONFIG=experiments/cifar_base.yaml SCENARIO=experiments/chaos/mixed_200.yaml \
    OVERRIDES="name=e5_integration_mixed_200 rounds=200 secagg.enabled=true secagg.plus.enabled=true" TIMEOUT=43000 \
    sub "E5 integration 200 rounds (5 nodes)" --job-name=e5-integration --nodes=5 --cpus-per-task=16 --mem=48G \
    --time=12:00:00 --dependency="$DEP" scripts/slurm/deploy.sbatch

column -t -s $'\t' "$J"
squeue -u "$USER" -o "%.10i %.16j %.2t %.10M %.5D %R"

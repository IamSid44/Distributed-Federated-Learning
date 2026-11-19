#!/bin/bash
# CPU cluster, batch 3: resubmits what the 10 GB home quota cut short on 18 Nov (E5 failpoints from run 42,
# E0, the 200-round integration run, WS0 gate run 2 + cross-run checkers, demo act 4 deployed, the E7
# SecAgg+ abort-rate job), now pruning blobs after each verified run (dfl.deploy.prune; E0 keeps its blobs
# because analysis/e0.py compares the final models through them). Drivers skip finished runs.
#   bash scripts/server/cluster_batch3.sh
set -euo pipefail
cd ~/dfl
source env.sh
mkdir -p runs/_slurm runs/_plans logs
J=runs/_slurm/jobs.tsv
O=runs/_slurm/%x-%j.out
export DFL_PRUNE_BLOBS=1 PRUNE_BLOBS=1

sub() {  # sub <what> <sbatch args...>   -> prints the job id
    local what=$1; shift
    local id
    id=$(sbatch --parsable "$@")
    printf '%s\t%s\t%s\n' "$id" "$(date '+%F %T')" "$what" >> "$J"
    echo "$id"
}

sub "E5 failpoints, resume (prune blobs)" --job-name=e5-failpoints --cpus-per-task=16 --mem=24G --time=24:00:00 \
    --output=$O --wrap "python -u -m dfl.deploy.experiments e5 --trials 5 --modes plain secagg"
sub "E0 equivalence, resume (blobs kept)" --job-name=e0 --cpus-per-task=16 --mem=24G --time=12:00:00 --output=$O \
    --wrap "python -u -m dfl.deploy.experiments e0 --seeds 0 1 2"

CONFIG=experiments/cifar_base.yaml SCENARIO=experiments/chaos/mixed_200.yaml \
    OVERRIDES="name=e5_integration_mixed_200 rounds=200 secagg.enabled=true secagg.plus.enabled=true" TIMEOUT=43000 \
    sub "E5 integration 200 rounds (5 nodes), rerun (prune blobs)" --job-name=e5-integration --nodes=5 \
    --cpus-per-task=16 --mem=48G --time=12:00:00 scripts/slurm/deploy.sbatch

G2=$(CONFIG=experiments/e5/base.yaml SCENARIO=experiments/chaos/mixed.yaml OVERRIDES="name=chaos_mixed rounds=50" \
    TIMEOUT=5400 sub "WS0 gate run 2, rerun (mixed chaos, 3 nodes)" --job-name=ws0-gate-2 --nodes=3 \
    --time=02:00:00 scripts/slurm/deploy.sbatch)
sub "WS0 gate cross-run checkers" --job-name=ws0-check --cpus-per-task=2 --mem=4G --time=00:30:00 --output=$O \
    --dependency="afterok:$G2" --wrap "python -u -m dfl.checkers.post \$(ls -d runs/*_chaos_mixed_deploy_* | tail -n 2)"

sub "Demo act 4 deployed, rerun" --job-name=demo-act4d --cpus-per-task=16 --mem=32G --time=01:00:00 --output=$O \
    --wrap "python -u scripts/demo/demo.py act4 --deployed --no-pause --no-browser --no-dashboard"
sub "E7 SecAgg+ abort rate vs dropout, rerun (d=10000, 50 reps; analyse with --d)" --job-name=e7-failrate \
    --cpus-per-task=4 --mem=8G --time=02:00:00 --output=$O \
    --wrap "python -u -m dfl.secagg.bench --plus --d 10000 --n 50 100 200 500 1000 --drop 0.1 0.2 0.3 --reps 50"

column -t -s $'\t' "$J" | tail -n 7
squeue -u "$USER" -o "%.10i %.16j %.2t %.10M %.5D %R"

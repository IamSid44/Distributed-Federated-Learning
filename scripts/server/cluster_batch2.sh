#!/bin/bash
# CPU cluster, batch 2: the WS0 gate (the mixed chaos scenario twice on 3 nodes, then the cross-run
# checkers: both runs must agree round by round and on the final model hash, C10) and an end-to-end,
# non-interactive pass through the live demo (prepare, acts 1-5, act 4 deployed) on one node.
# Same conventions as cluster_batch1.sh (job ids appended to runs/_slurm/jobs.tsv).
#   bash scripts/server/cluster_batch2.sh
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

GATE=()
for i in 1 2; do
    GATE+=("$(CONFIG=experiments/e5/base.yaml SCENARIO=experiments/chaos/mixed.yaml \
        OVERRIDES="name=chaos_mixed rounds=50" TIMEOUT=5400 \
        sub "WS0 gate run $i (mixed chaos, 3 nodes)" --job-name=ws0-gate-$i --nodes=3 --time=02:00:00 \
        scripts/slurm/deploy.sbatch)")
done
sub "WS0 gate cross-run checkers" --job-name=ws0-check --cpus-per-task=2 --mem=4G --time=00:30:00 --output=$O \
    --dependency="afterok:${GATE[0]}:${GATE[1]}" \
    --wrap "python -u -m dfl.checkers.post \$(ls -d runs/*_chaos_mixed_deploy_* | tail -n 2)"

D="python -u scripts/demo/demo.py"
F="--no-pause --no-browser --no-dashboard --dash-port 18080 --obs-port 17900"
sub "Demo dry run: prepare, acts 1-5, act 4 deployed (laptop profile)" --job-name=demo-check --cpus-per-task=16 \
    --mem=32G --time=03:00:00 --output=$O \
    --wrap "$D prepare; $D all $F; $D act4 --deployed $F"

column -t -s $'\t' "$J" | tail -n 4
squeue -u "$USER" -o "%.10i %.16j %.2t %.10M %.5D %R"

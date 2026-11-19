#!/bin/bash
# ============================================================================================
# Multi-node DFL deployment under chaos on a CPU SLURM cluster (no root, no Docker).
#
# Usage (from the repo root, on the shared filesystem, with .venv built):
#   sbatch scripts/slurm/deploy.sbatch                                   # defaults below
#   CONFIG=experiments/e5/base.yaml SCENARIO=experiments/chaos/leader_kill.yaml \
#       OVERRIDES="rounds=10 clients.n=8" sbatch --nodes=4 scripts/slurm/deploy.sbatch
#   SCENARIO=none sbatch scripts/slurm/deploy.sbatch                     # no chaos engine
#   200-round integration run:
#   CONFIG=experiments/cifar_base.yaml SCENARIO=experiments/chaos/mixed_200.yaml \
#       OVERRIDES="rounds=200 secagg.enabled=true secagg.plus.enabled=true" TIMEOUT=36000 \
#       sbatch --nodes=7 --time=12:00:00 scripts/slurm/deploy.sbatch
#
# What happens:
#   1. prepare: write client shards (shared FS) and the plan: roles from $SLURM_JOB_NODELIST
#      (h0-h2 coordinators r0-r2, h3-h4 blob nodes, clients round-robin over h3..), ports from
#      the job id, every cross-process connection routed through a chaos proxy on the dialing node.
#   2. one agent per node (srun --ntasks-per-node=1): spawns that node's processes, hosts its
#      proxies, restarts crashed coordinators and blob nodes, obeys the chaos engine.
#   3. drive (here, on h0): plays the scenario, waits for the coordinators to finish, heals,
#      shuts the agents down.
#   4. collect push on every node (node-local dir -> runs/<id>/procs/<host>/), then merge into
#      the usual run layout, then the post-run checkers C1-C10.
# Node-local state lives in ${SLURM_TMPDIR:-/tmp/$USER/dfl/$SLURM_JOB_ID}; plan, shards and the
# run directory are on the shared filesystem (runs/<run_id>/, plan also in runs/_plans/).
# Status while it runs:  .venv/bin/python -m dfl.chaos.control --plan runs/_plans/<jobid>.json status
# ============================================================================================
#SBATCH --job-name=dfl-deploy
#SBATCH --nodes=7                 # >= 5 gives every coordinator and blob node its own machine
#SBATCH --ntasks-per-node=1       # one agent per node
#SBATCH --cpus-per-task=8         # the agent's processes on this node (raise for large client counts)
#SBATCH --mem=16G                 # shared nodes: no --exclusive (add it on the command line if needed)
#SBATCH --time=04:00:00
#SBATCH --output=runs/_slurm/deploy-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs/_slurm runs/_plans

PY=${PY:-$PWD/.venv/bin/python}
CONFIG=${CONFIG:-experiments/e5/base.yaml}
SCENARIO=${SCENARIO:-experiments/chaos/mixed_200.yaml}
REPLICAS=${REPLICAS:-3}
OVERRIDES=${OVERRIDES:-}
TIMEOUT=${TIMEOUT:-7200}          # drive: give up after this many seconds
SKEW_MS=${SKEW_MS:-50}            # C5 tolerance for clock skew between leader nodes
RESTART_AFTER=${RESTART_AFTER:-3}
LOCAL_ROOT=${SLURM_TMPDIR:-/tmp/$USER/dfl/$SLURM_JOB_ID}/run
PLAN=$PWD/runs/_plans/$SLURM_JOB_ID.json
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

SCEN_ARGS=()
if [ "$SCENARIO" != "none" ]; then SCEN_ARGS=(--scenario "$SCENARIO"); fi

echo "== prepare ($SLURM_JOB_NUM_NODES nodes: $SLURM_JOB_NODELIST)"
# shellcheck disable=SC2086
"$PY" -m dfl.deploy.slurm prepare --config "$CONFIG" --plan-out "$PLAN" --replicas "$REPLICAS" \
    --jobid "$SLURM_JOB_ID" --local-root "$LOCAL_ROOT" --restart-after "$RESTART_AFTER" \
    ${SCEN_ARGS[@]+"${SCEN_ARGS[@]}"} $OVERRIDES
RUN_DIR=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['shared_root'])" "$PLAN")
echo "run dir: $RUN_DIR"

echo "== agents"
# --overlap lets the later collect step and this one share nodes; agents exit on shutdown.
srun --overlap --nodes="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" \
    --kill-on-bad-exit=0 bash -c "mkdir -p '$LOCAL_ROOT' && exec '$PY' -m dfl.deploy.agent --plan '$PLAN' --host auto" \
    > "runs/_slurm/agents-$SLURM_JOB_ID.log" 2>&1 &
AGENTS=$!

echo "== drive"
set +e
"$PY" -m dfl.deploy.slurm drive --plan "$PLAN" ${SCEN_ARGS[@]+"${SCEN_ARGS[@]}"} --timeout "$TIMEOUT"
DRIVE=$?
set -e
wait "$AGENTS" || true

echo "== collect"
srun --overlap --nodes="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
    "$PY" -m dfl.deploy.collect push --plan "$PLAN" --host auto
"$PY" -m dfl.deploy.collect merge --plan "$PLAN"

echo "== checkers"
set +e
"$PY" -m dfl.checkers.post "$RUN_DIR" --skew-ms "$SKEW_MS"
CHECKS=$?
set -e
if [ "${PRUNE_BLOBS:-0}" = "1" ]; then "$PY" -m dfl.deploy.prune "$RUN_DIR" || true; fi   # keep the final model only
echo "drive exit $DRIVE, checkers exit $CHECKS, run dir $RUN_DIR"
exit $(( DRIVE != 0 || CHECKS != 0 ))

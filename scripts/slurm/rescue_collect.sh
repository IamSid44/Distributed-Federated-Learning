#!/bin/bash
# Finish a deploy.sbatch job whose drive succeeded but whose collect step failed (e.g. a full home quota):
# push every node's node-local directory again (one srun step per node; the node-local data survives the
# job), merge, run the post-run checkers and, with PRUNE_BLOBS=1, prune the blobs. Run from the repo root.
#   PRUNE_BLOBS=1 bash scripts/slurm/rescue_collect.sh <jobid>
set -euo pipefail
JOB=$1
PY=${PY:-$PWD/.venv/bin/python}
PLAN=$PWD/runs/_plans/$JOB.json
RUN_DIR=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['shared_root'])" "$PLAN")
for host in $("$PY" -c "import json,sys; print(' '.join(n['host'] for n in json.load(open(sys.argv[1]))['nodes']))" "$PLAN"); do
    srun -w "$host" --job-name=rescue-$JOB --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:20:00 \
        "$PY" -m dfl.deploy.collect push --plan "$PLAN" --host auto
done
"$PY" -m dfl.deploy.collect merge --plan "$PLAN" > /dev/null
set +e
"$PY" -m dfl.checkers.post "$RUN_DIR" --skew-ms "${SKEW_MS:-50}"
CHECKS=$?
set -e
if [ "${PRUNE_BLOBS:-0}" = "1" ]; then "$PY" -m dfl.deploy.prune "$RUN_DIR"; fi
echo "rescued job $JOB: checkers exit $CHECKS, run dir $RUN_DIR"

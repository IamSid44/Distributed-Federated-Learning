#!/bin/bash
# One E10 lane: works through FedLoRA grids entry by entry. Any number of lanes (on either GPU) share the
# entries through claim directories (mkdir is atomic): runs/_claims/e10/<grid stem>_<index>. Finished
# entries are skipped (the runners' own check), so a lane can be restarted at any time. A failed entry
# (e.g. CUDA out of memory on a shared GPU) releases its claim and is retried on the next pass, after a
# pause; the lane gives up after PASSES passes (default 4). With E10_MIN_FREE_GB set, an entry starts
# only once that much GPU memory is free (dfl.grid.wait_for_gpu_memory).
#   bash scripts/server/e10_lane.sh <runner module>:<grid> [<runner module>:<grid> ...]
#   e.g. bash scripts/server/e10_lane.sh dfl.fedlora.run:experiments/e10/headline_1.5b.yaml
# A claim left by a killed lane blocks that entry: remove runs/_claims/e10/<stem>_<i> to free it.
set -uo pipefail
CLAIMS=runs/_claims/e10
PASSES=${PASSES:-4}
mkdir -p "$CLAIMS"
for ((pass = 1; pass <= PASSES; pass++)); do
    failed=0
    for spec in "$@"; do
        mod=${spec%%:*}; grid=${spec#*:}; stem=$(basename "$grid" .yaml)
        n=$(python -m "$mod" --grid "$grid" --list | wc -l)
        for ((i = 0; i < n; i++)); do
            line=$(python -m "$mod" --grid "$grid" --list | sed -n "$((i + 1))p")
            [[ $line == *done ]] && continue
            mkdir "$CLAIMS/${stem}_$i" 2>/dev/null || continue   # another lane has it
            echo "$(hostname) pid $$ gpu ${CUDA_VISIBLE_DEVICES:-} $(date -Is)" > "$CLAIMS/${stem}_$i/owner"
            # Shared GPU: reserve it (grid workers with DFL_GPU_YIELD_FILE pointing at E10_RESERVE_FILE hold back
            # while the file is fresh), wait for E10_MIN_FREE_GB free, start, and drop the reservation once the
            # model has had 3 minutes to load.
            R=${E10_RESERVE_FILE:-}
            TOUCHER=""
            if [ -n "$R" ]; then (while true; do touch "$R"; sleep 60; done) & TOUCHER=$!; fi
            python -c "import os; from dfl.grid import wait_for_gpu_memory as w; w(float(os.environ.get('E10_MIN_FREE_GB', '0')))"
            echo "=== $(date '+%F %T') pass $pass lane start $stem[$i]: $line"
            python -u -m "$mod" --grid "$grid" --index "$i" &
            PY=$!
            if [ -n "$TOUCHER" ]; then (sleep 180; kill "$TOUCHER" 2>/dev/null; rm -f "$R") & fi
            wait "$PY"
            rc=$?
            if [ -n "$TOUCHER" ]; then kill "$TOUCHER" 2>/dev/null; fi
            echo "=== $(date '+%F %T') lane end $stem[$i]: exit $rc"
            if [ "$rc" -ne 0 ]; then
                failed=$((failed + 1))
                rm -rf "${CLAIMS:?}/${stem}_$i"   # let a later pass (or another lane) retry it
            fi
        done
    done
    [ "$failed" -eq 0 ] && break
    echo "=== $(date '+%F %T') pass $pass: $failed entr(y/ies) failed; retrying in 10 min"
    sleep 600
done
echo "=== lane finished: $*"

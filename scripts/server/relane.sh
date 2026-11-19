#!/bin/bash
# Restart an E10 lane window on the current lane script once its running entry has finished:
# wait for that entry's PID to exit, close the window, free claims whose owning lane is gone, relaunch.
#   bash scripts/server/relane.sh <window> <pid of the running entry>
set -uo pipefail
WIN=$1; PID=$2
cd "$(dirname "$0")/../.."
while kill -0 "$PID" 2>/dev/null; do sleep 20; done
tmux kill-window -t "dfl:$WIN" 2>/dev/null
sleep 3
for c in runs/_claims/e10/*/; do
    owner=$(awk '{print $3}' "$c/owner" 2>/dev/null)
    [[ $owner =~ ^[0-9]+$ ]] && ! kill -0 "$owner" 2>/dev/null && rm -rf "$c" && echo "freed $(basename "$c")"
done
ONLY="$WIN" bash scripts/server/gpu_e10.sh
echo "relaunched $WIN at $(date '+%F %T')"

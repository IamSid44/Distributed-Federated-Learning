#!/usr/bin/env bash
# Recorded backup of the demo acts.
#   scripts/demo/record.sh --act 2            record act 2 headless and save runs/_demo/backup/act2
#   scripts/demo/record.sh --act all          record acts 1 to 5
#   scripts/demo/record.sh --replay 2 [--speed 5]   replay the saved backup of act 2 into the dashboard
set -u
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
if   [ -x .venv/Scripts/python.exe ]; then py=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ];        then py=.venv/bin/python
else py="${PYTHON:-python3}"; fi
act=""; replay=""; speed=5; rest=()
while [ $# -gt 0 ]; do
  case "$1" in
    --act) act="$2"; shift 2;;
    --replay) replay="$2"; shift 2;;
    --speed) speed="$2"; shift 2;;
    *) rest+=("$1"); shift;;
  esac
done
if [ -n "$replay" ]; then exec "$py" -u scripts/demo/demo.py replay "$replay" --speed "$speed" "${rest[@]}"; fi
[ -z "$act" ] && { echo "give --act 1..5|all or --replay 1..5"; exit 2; }
[ "$act" = all ] && acts="1 2 3 4 5" || acts="$act"
worst=0
for a in $acts; do
  "$py" -u scripts/demo/demo.py record "$a" "${rest[@]}"; rc=$?
  [ $rc -gt $worst ] && worst=$rc
done
exit $worst

#!/usr/bin/env bash
# Act 3 of the live demo. Usage:  scripts/demo/act3_secagg_dropout.sh [--rounds N] [--clients N] [--profile laptop|cluster] [flags]
# Env vars work too (DEMO_ROUNDS, DEMO_CLIENTS, DEMO_PROFILE, DEMO_NO_PAUSE=1, ...); see scripts/demo/README.md.
set -u
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
if   [ -x .venv/Scripts/python.exe ]; then py=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ];        then py=.venv/bin/python
else py="${PYTHON:-python3}"; fi
exec "$py" -u scripts/demo/demo.py act3 "$@"

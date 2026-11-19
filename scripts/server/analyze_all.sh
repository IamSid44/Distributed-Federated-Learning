#!/bin/bash
# Runs every analysis whose runs are finished; one log line per script with its exit code.
cd "$(dirname "$0")/../.."
for a in "e1.py --tag cifar" "e1.py --tag femnist" "e2.py --tag cifar" "e3.py --tag cifar" "e4.py --tag cifar" \
         "e6.py --tag cifar" "e8.py" "e8.py --tag cifar" "e9.py" "e9.py --tag cifar" \
         "e10.py --prefix e10s" "e10.py --prefix e10h" "e10.py flat" "e10.py deployed --name e10dep" \
         "e11.py" "e13.py" "e13.py --tag mnist" "e14.py"; do
    echo "=== analysis/$a"
    python -u analysis/$a 2>&1 | tail -n 25
    echo "=== exit ${PIPESTATUS[0]}: analysis/$a"
done

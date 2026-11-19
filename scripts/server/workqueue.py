"""Work through a list of registry experiments with several cooperating processes on one machine.

    python scripts/server/workqueue.py grids   E1:cifar E2:cifar ...   # a grid worker; start several of these
    python scripts/server/workqueue.py singles E1:cifar E2:cifar ...   # the one process for the non-grid steps
    python scripts/server/workqueue.py show    E1:cifar E2:cifar ...   # print both command lists, run nothing

`grids` runs every grid step (dfl.grid, any runner) in the given order with --claim, so any number of
grid workers share the runs without doing one twice, and each resumes where the grid stopped. `singles`
runs every other step (centralized baselines, SWIM simulations, ...) once, in order; start only one.
FedLoRA and deployment steps are skipped here: they have their own windows. Analysis is not run.
"""

from __future__ import annotations

import subprocess
import sys

from dfl.exp import ROOT, build_plan, load_registry, step_commands

# shadow needs the finished E9 grid, so it is run by hand afterwards
PASSES = 3
SKIP = {"fedlora", "fedlora_deploy", "deploy", "deploy_chaos", "secagg_bench", "raft_sim", "shadow"}


def commands(specs: list[str]) -> tuple[list[list[str]], list[list[str]]]:
    reg = load_registry()
    default_seeds = list(reg.get("seeds", [0, 1, 2]))
    grids: list[list[str]] = []
    singles: list[list[str]] = []
    for spec in specs:
        exp, _, variant = spec.partition(":")
        plan = build_plan(reg, exp, variant or None)
        for st in plan.steps:
            if st["kind"] in SKIP:
                continue
            for cmd in step_commands(st, plan.exp, plan.variant, None, default_seeds, None, [], materialize=True):
                if "dfl.grid" in cmd[:4]:
                    if [*cmd, "--claim"] not in grids:
                        grids.append([*cmd, "--claim"])
                elif cmd not in singles:
                    singles.append(cmd)
    return grids, singles


def main() -> int:
    role, specs = sys.argv[1], sys.argv[2:]
    grids, singles = commands(specs)
    todo = {"grids": grids, "singles": singles}.get(role)
    if role == "show":
        for name, cmds in (("grids", grids), ("singles", singles)):
            print(f"# {name}")
            for c in cmds:
                print("python " + " ".join(c[1:]))
        return 0
    if todo is None:
        raise SystemExit(f"unknown role {role!r}: grids | singles | show")
    # Grid runs that fail (e.g. CUDA out of memory on a shared GPU) stay "todo"; later passes retry them,
    # finished runs are skipped. Singles run once.
    passes = PASSES if role == "grids" else 1
    failed = 0
    for p in range(1, passes + 1):
        failed = 0
        for i, cmd in enumerate(todo, 1):
            print(f"=== pass {p} [{i}/{len(todo)}] python {' '.join(cmd[1:])}", flush=True)
            rc = subprocess.run(cmd, cwd=ROOT).returncode
            failed += rc != 0
            print(f"=== pass {p} [{i}/{len(todo)}] exit {rc}", flush=True)
        if not failed:
            break
    print(f"=== queue finished, {failed} command(s) failed in the last pass", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

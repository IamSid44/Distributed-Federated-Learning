"""Deployment-mode experiments: real processes over gRPC on one machine.

    python -m dfl.deploy.experiments e5 [--trials 5] [--modes plain secagg]
    python -m dfl.deploy.experiments e0 [--seeds 0 1 2]
    python -m dfl.deploy.experiments e11 [--seeds 0 1 2]

E5  Does training survive the leader dying in every phase? For each phase, the Raft leader
    exits at that exact point of round 1 (a failpoint) and restarts from disk; one no-fault
    run per trial seed is the reference. Every run is then checked with C1 to C9, and its final
    model hash is compared with the reference's (analysis/e5.py).
E0  Do emulation and deployment agree? Same config and seed, once in-process and once as
    separate processes over gRPC; compare final model hashes and weights (analysis/e0.py).

Finished runs (a run directory with meta.json) are skipped, so an interrupted batch resumes.
Each run goes through dfl.deploy.local, i.e. plan -> node agent -> chaos proxies on every link
(no rules set, so traffic is only relayed) -> merged run directory, the same path as a cluster run.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from dfl.runs import RUNS_ROOT

ROOT = Path(__file__).resolve().parents[2]
PHASES = {
    "plain": ["before_open", "after_open", "collecting", "after_deadline", "after_aggregated", "after_committed"],
    "secagg": ["before_open", "after_open", "keys", "collecting", "after_deadline", "unmasking",
               "after_aggregated", "after_committed"],
}


def finished(name: str) -> Path | None:
    for d in sorted(RUNS_ROOT.glob(f"*_{name}_*")):
        if (d / "meta.json").exists() and yaml.safe_load((d / "config.yaml").read_text()).get("name") in (
                name, f"{name}_deploy"):
            return d
    return None


def deploy(config: str, overrides: list[str], replicas: int = 3, timeout: int = 900,
           prune: bool | None = None) -> Path | None:
    """One deployed run plus the post-run checkers. prune (default: DFL_PRUNE_BLOBS=1 in the environment)
    then deletes every blob but the final model once the checks passed (dfl.deploy.prune), so long sweeps
    fit a small disk quota."""
    cmd = [sys.executable, "-u", "-m", "dfl.deploy.local", "--config", config, "--replicas", str(replicas),
           "--restart-after", "2", "--timeout", str(timeout), *overrides]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    m = re.search(r"run dir: (.+)", out.stdout)
    if not m:
        print(out.stdout[-2000:], out.stderr[-2000:], sep="\n", flush=True)
        return None
    run_dir = Path(m.group(1).strip())
    subprocess.run([sys.executable, "-m", "dfl.checkers.post", str(run_dir)], capture_output=True, cwd=ROOT)
    if prune is None:
        prune = os.environ.get("DFL_PRUNE_BLOBS") == "1"
    if prune:
        from dfl.deploy.prune import prune as prune_run

        print(f"  prune: {prune_run(run_dir)}", flush=True)
    return run_dir


def e5(trials: int, modes: list[str]) -> None:
    config = str(ROOT / "experiments" / "e5" / "base.yaml")
    todo = [(m, t, p) for t in range(trials) for m in modes for p in ["none", *PHASES[m]]]
    print(f"E5: {len(todo)} runs", flush=True)
    for i, (mode, trial, phase) in enumerate(todo, 1):
        name = f"e5_{mode}_{phase}_t{trial}"
        if finished(name):
            continue
        ov = [f"name={name}", f"seed={trial}", f"secagg.enabled={'true' if mode == 'secagg' else 'false'}"]
        if phase != "none":
            ov.append(f"chaos.failpoints=[{{round: 1, point: {phase}}}]")
        run_dir = deploy(config, ov)
        print(f"[{i}/{len(todo)}] {name}: {run_dir.name if run_dir else 'FAILED'}", flush=True)


def e0(seeds: list[int]) -> None:
    config = str(ROOT / "experiments" / "e0" / "base.yaml")
    # Bit-identity needs the same intra-op thread count on both sides (conv reductions are split across
    # threads): pin it for the emulation subprocess and, through the environment, the deployed clients.
    from dfl.common.cpus import client_threads
    from dfl.config import load_config

    os.environ.setdefault("OMP_NUM_THREADS", str(client_threads(int(load_config(config, [])["clients"]["n"]))))
    for seed in seeds:
        name = f"e0_s{seed}"
        if not finished(f"{name}_emulation"):
            subprocess.run([sys.executable, "-u", "-m", "dfl.emulation.run", "--config", config, "--quiet",
                            f"name={name}_emulation", f"seed={seed}"], cwd=ROOT, check=False)
        if not finished(name):
            run_dir = deploy(config, [f"name={name}", f"seed={seed}"])  # pruning keeps the final model e0 reads
            print(f"E0 seed {seed} deployment: {run_dir.name if run_dir else 'FAILED'}", flush=True)


def e11(seeds: list[int]) -> None:
    """Sync FedAvg vs async FedBuff as real processes under the same straggler profile."""
    for seed in seeds:
        for mode in ("sync", "async"):
            name = f"e11dep_{mode}_s{seed}"
            if finished(name):
                continue
            run_dir = deploy(str(ROOT / "experiments" / "e11" / f"deploy_{mode}.yaml"),
                             [f"name={name}", f"seed={seed}"], timeout=1800)
            print(f"E11 {name}: {run_dir.name if run_dir else 'FAILED'}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["e5", "e0", "e11"])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--modes", nargs="+", default=["plain", "secagg"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.experiment == "e5":
        e5(a.trials, a.modes)
    elif a.experiment == "e11":
        e11(a.seeds)
    else:
        e0(a.seeds)


if __name__ == "__main__":
    main(sys.argv[1:])

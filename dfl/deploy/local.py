"""Run the full deployment on one machine: 2 blob nodes, the coordinator (or 3 Raft
replicas) and N clients, each its own OS process talking gRPC over localhost, through the
same path as a cluster run: plan (dfl.deploy.plan) -> node agents with chaos proxies
(dfl.deploy.agent) -> optional chaos scenario (dfl.chaos.engine) -> merge (dfl.deploy.collect).

    python -m dfl.deploy.local --config CFG [--replicas 3] [--restart-after 3] [--timeout 3600]
                               [--scenario experiments/chaos/leader_kill.yaml] [--hosts 1] [key=value ...]

Ports come from a free 100-port block, and every process gets the same config overrides, so all
processes hash the same config. Node-local files go to runs/_procs/<stamp>/ (logs/, plan.json);
the run directory runs/<stamp>_<name>_deploy_<hash>/ gets the merged layout (state/ and blobs/
are moved there). The run name gets a `_deploy` suffix so analysis never mixes deployed and
emulated runs. A coordinator replica that dies (a failpoint exits with code 137, or the scenario
kills it) is restarted by its agent from its on-disk state after --restart-after seconds
(< 0: never). --hosts K > 1 spreads the roles over K loopback "nodes" 127.0.0.1..127.0.0.K (one
agent each), so partitions isolate a node as they would on the cluster; with one host a
partition can only cut the links into the target.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

from dfl.deploy import plan_schema
from dfl.deploy.agent import hard_kill, spawn
from dfl.deploy.collect import merge
from dfl.deploy.plan import build
from dfl.runs import RUNS_ROOT


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def free_block(size: int = 100, tries: int = 50) -> int:
    """Base of `size` consecutive ports that are all bindable right now."""
    rnd = random.Random()
    for _ in range(tries):
        base = rnd.randrange(30000, 60000 - size, 100)
        socks = []
        try:
            for p in range(base, base + size):
                s = socket.socket()
                socks.append(s)
                s.bind(("0.0.0.0", p))
            return base
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise RuntimeError("no free block of ports")


def prepare_data(cfg: dict) -> str:
    """What the clients read, written once before any process starts: the vision shard files, or
    for a FedLoRA run (workload: fedlora) each client's tokenized text-domain cache, so clients
    never race to download / tokenize it. Returns a one-line summary."""
    try:
        from dfl.workloads import is_fedlora, prepare_fedlora_data
    except ImportError:  # a checkout without the FedLoRA workload
        is_fedlora = None
    if is_fedlora is not None and is_fedlora(cfg):
        prepare_fedlora_data(cfg)  # every client's text-domain token cache (dfl.fedlora.textdomains)
        return f"fedlora text domains: {int(cfg['clients']['n'])} clients ready"
    from dfl.data.shards import write_shards

    return f"shards: {write_shards(cfg)}"


def stop_agents(plan: dict, agents: list[subprocess.Popen], grace: float = 30.0) -> None:
    """Wait `grace` s for the agents to exit, then ask the survivors to shut down, then kill
    their trees. (On Windows they are also in this process's kill-on-close job, and they watch
    our pid, so they die with us even if this never runs.)"""
    end = time.monotonic() + grace
    for p in agents:
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=max(0.0, end - time.monotonic()))
    alive = [p for p in agents if p.poll() is None]
    if alive:
        from dfl.chaos.control import Cluster

        with contextlib.suppress(Exception):
            asyncio.run(Cluster(plan).broadcast({"op": "shutdown"}, timeout=15.0))
    for p in alive:
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            hard_kill(p)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=5)



def proc_dir_name(stamp: str) -> str:
    """runs/_procs/<name> for one launch. runs/ is often on a shared filesystem (a SLURM home), and two
    launches in the same second (two jobs starting together) must not share a directory: host and pid
    make it unique."""
    return f"{stamp}-{socket.gethostname().split('.')[0]}-{os.getpid()}"

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--replicas", type=int, default=0, help="0: single coordinator; 3: Raft")
    ap.add_argument("--restart-after", type=float, default=3.0, help="restart a dead replica (s); <0: never")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--scenario", default=None, help="chaos scenario YAML (default: the config's chaos.scenario)")
    ap.add_argument("--hosts", type=int, default=1, help="loopback nodes 127.0.0.1..127.0.0.K")
    ap.add_argument("--grace", type=float, default=30.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    from dfl.config import load_config

    scenario = a.scenario or load_config(a.config, a.overrides)["chaos"]["scenario"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    hosts = [f"127.0.0.{i + 1}" for i in range(max(1, a.hosts))]
    plan = build(a.config, hosts, a.overrides, replicas=a.replicas, base=free_block(),
                 local_root=str(RUNS_ROOT / "_procs" / proc_dir_name(stamp)), scenario=scenario,
                 restart_after=a.restart_after,
                 stamp=stamp)
    meta = plan["meta"]
    node = Path(plan["local_root"])
    node.mkdir(parents=True, exist_ok=True)
    plan_path = node / "plan.json"
    plan_schema.dump(plan, plan_path)
    run_dir = Path(plan["shared_root"])
    run_dir.mkdir(parents=True, exist_ok=True)
    print(prepare_data(load_config(meta["config"], meta["overrides"])), flush=True)

    agents = []
    (node / "logs").mkdir(exist_ok=True)
    for h in hosts:
        out = (node / "logs" / f"agent_{h}.log").open("ab")
        agents.append(spawn([sys.executable, "-u", "-m", "dfl.deploy.agent", "--plan", str(plan_path),
                             "--host", h, "--parent-pid", str(os.getpid())],
                            stdout=out, stderr=subprocess.STDOUT, cwd=Path.cwd()))
        out.close()
    n_procs = sum(len(n["procs"]) for n in plan["nodes"])
    print(f"started {len(agents)} agent(s) for {n_procs} processes, logs in {node / 'logs'}, run {run_dir.name}",
          flush=True)

    from dfl.deploy.slurm import drive

    code, grace = 1, 30.0
    try:
        code = asyncio.run(drive(plan, scenario, a.timeout, a.grace, agent_timeout=60.0,
                                 say=lambda s: print(s, flush=True)))
    except KeyboardInterrupt:
        print("interrupted: stopping the agents and their processes", flush=True)
        code, grace = 130, 0.0
    finally:
        stop_agents(plan, agents, grace)
        summary = merge(run_dir, [node])
        print(f"merged: {summary['counts']}", flush=True)
    print(f"run dir: {run_dir}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

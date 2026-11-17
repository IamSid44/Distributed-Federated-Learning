"""SLURM side of a multi-node deployment (driven by scripts/slurm/deploy.sbatch).

    python -m dfl.deploy.slurm prepare --config CFG --plan-out PLAN [--hosts ...] [--scenario S]
                                       [--local-root DIR] [--replicas 3] [key=value ...]
    python -m dfl.deploy.slurm drive --plan PLAN [--scenario S] [--timeout 7200] [--grace 30]

prepare writes what the clients read (shard files, or the FedLoRA text-domain caches; shared FS)
and the plan (dfl.deploy.plan).
drive runs on h0 after the agents have been started (one per node): it waits for every agent,
plays the scenario with the chaos engine (logging to <shared_root>/chaos.jsonl), and once the
coordinators are done (all exited, or `grace` seconds after the first one exited 0) stops the
engine (which heals every fault) and shuts every agent down. Exit code 0 when some coordinator
exited 0 and none crashed for good (one held down by the scenario does not count).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import sys
import time
from pathlib import Path

from dfl.chaos.control import Cluster
from dfl.deploy import plan_schema

log = logging.getLogger("dfl.drive")
LIVE = ("new", "running", "paused", "killing", "restarting")


def coords_done(views: dict[str, dict], coords: list[str]) -> tuple[bool, bool]:
    """(all coordinators finished, at least one exited 0)."""
    states = [views.get(c) for c in coords]
    if any(v is None for v in states):
        return False, False
    finished = all(v["state"] not in LIVE for v in states)
    return finished, any(v["state"] == "exited" and v["rc"] == 0 for v in states)


def outcome(views: dict[str, dict], coords: list[str]) -> int:
    vs = [views.get(c) or {} for c in coords]
    ok = any(v.get("rc") == 0 for v in vs)
    crashed = [v for v in vs if v.get("state") == "exited" and v.get("rc") not in (0, None)]
    return 0 if ok and not crashed else 1


async def drive(plan: dict, scenario: str | None = None, timeout: float = 7200.0, grace: float = 30.0,
                agent_timeout: float = 180.0, say=print) -> int:
    c = Cluster(plan)
    await c.wait_agents(agent_timeout)
    say(f"agents up on {len(c.hosts)} host(s); run {plan['run_id']}")
    stop = asyncio.Event()
    engine_task = None
    if scenario:
        from dfl.chaos.engine import Engine
        from dfl.chaos.scenario import load

        eng = Engine(plan, load(scenario), cluster=c, log_path=Path(plan["shared_root"]) / "chaos.jsonl")
        engine_task = asyncio.ensure_future(eng.run(stop))
        say(f"chaos scenario {scenario}: {len(eng.sc.events)} timeline events")
    coords = c.procs("coord")
    end = time.monotonic() + timeout
    first_ok: float | None = None
    views: dict[str, dict] = {}
    code = 1
    try:
        while True:
            views = await c.proc_views() or views
            finished, any_ok = coords_done(views, coords)
            if any_ok and first_ok is None:
                first_ok = time.monotonic()
            if finished or (first_ok is not None and time.monotonic() - first_ok > grace):
                code = outcome(views, coords)
                break
            if time.monotonic() > end:
                say("timeout: coordinators still running")
                break
            if engine_task is not None and engine_task.done() and engine_task.exception() is not None:
                say(f"chaos engine failed: {engine_task.exception()!r}")
                engine_task = None
            await asyncio.sleep(1.0)
    finally:
        stop.set()
        if engine_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(engine_task, 30.0)
        replies = await c.broadcast({"op": "shutdown"}, timeout=60.0)
        bad = {h: r.get("error") for h, r in replies.items() if not r.get("ok")}
        if bad:
            say(f"shutdown failed on {bad}")
    states = {n: (views.get(n) or {}).get("state") for n in coords}
    say(f"coordinators: {states} -> exit {code}")
    return code


def prepare(a: argparse.Namespace) -> dict:
    from dfl.config import load_config
    from dfl.deploy.local import prepare_data
    from dfl.deploy.plan import build, slurm_hosts

    hosts = a.hosts or slurm_hosts()
    plan = build(a.config, hosts, a.overrides, replicas=a.replicas,
                 jobid=int(a.jobid if a.jobid is not None else os.environ.get("SLURM_JOB_ID", "0")),
                 local_root=a.local_root, runs_root=a.runs_root, scenario=a.scenario,
                 restart_after=a.restart_after, collector=a.collector, dashboard=a.dashboard)
    meta = plan["meta"]
    cfg = load_config(meta["config"], meta["overrides"])
    shards = prepare_data(cfg)  # vision shards, or the FedLoRA text-domain caches (shared FS)
    Path(a.plan_out).parent.mkdir(parents=True, exist_ok=True)
    plan_schema.dump(plan, a.plan_out)
    Path(plan["shared_root"]).mkdir(parents=True, exist_ok=True)
    plan_schema.dump(plan, Path(plan["shared_root"]) / "plan.json")
    return {"plan": a.plan_out, "run_id": plan["run_id"], "shared_root": plan["shared_root"],
            "data": shards, "roles": meta["roles"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", required=True)
    p.add_argument("--plan-out", required=True)
    p.add_argument("--hosts", nargs="*", default=None)
    p.add_argument("--replicas", type=int, default=3)
    p.add_argument("--jobid", type=int, default=None)
    p.add_argument("--local-root", required=True)
    p.add_argument("--runs-root", default=None)
    p.add_argument("--scenario", default=None)
    p.add_argument("--restart-after", type=float, default=3.0)
    p.add_argument("--collector", default=None)
    p.add_argument("--dashboard", default=None)
    p.add_argument("overrides", nargs="*")
    d = sub.add_parser("drive")
    d.add_argument("--plan", required=True)
    d.add_argument("--scenario", default=None, help="default: the plan's scenario")
    d.add_argument("--timeout", type=float, default=7200.0)
    d.add_argument("--grace", type=float, default=30.0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if a.cmd == "prepare":
        print(json.dumps(prepare(a)))
        return 0
    plan = plan_schema.load(a.plan)
    scenario = a.scenario or (plan.get("meta") or {}).get("scenario")
    return asyncio.run(drive(plan, scenario, a.timeout, a.grace, say=lambda s: print(s, flush=True)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

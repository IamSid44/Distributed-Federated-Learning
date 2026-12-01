"""Deploy on a few LAN machines (lab PCs, laptops) without SLURM or Docker: the same plan, node
agents and chaos proxies as a cluster run, started by hand on each machine.

    python -m dfl.deploy.lan plan --config CFG --hosts IP_A IP_B IP_C [--replicas 3] [--scenario S]
                                  [--port-base 21000] [--python python] [--out PLAN] [key=value ...]
    python -m dfl.deploy.lan prepare --plan PLAN      # on every machine, before its agent starts

`plan` writes the plan (default runs/_plans/lan_<stamp>.json) and prints, per machine, the commands
to run from the repo root (every machine needs the same commit, its own .venv activated, and the
datasets the config uses): `prepare` (that machine's client data: shard files, or for a FedLoRA
config the text-domain caches), then `python -m dfl.deploy.agent --plan PLAN --host <its IP>`;
on machine A additionally the driver (`python -m dfl.deploy.slurm drive`, which is not SLURM
specific: it talks to the agents over TCP, plays the scenario and stops everything), the dashboard,
and afterwards the collection (`dfl.deploy.collect push` on every machine, copy the
runs/<run_id>/procs/<host>/ folders to machine A, `collect merge`, `dfl.checkers.post`).

Every path in the plan is relative to the repo root (config, local_root runs/_procs/<stamp>,
shared_root runs/<run_id>), so it works when the checkouts live in different places or on
different operating systems. Roles are those of dfl.deploy.plan: coordinators r0, r1, r2 on A, B,
C; blob nodes on A and B; clients round-robin over all machines. Ports: base+0..9 for the
services, base+10 for the agent, base+20.. for the chaos-proxy links; open them in the firewall
(inbound TCP base..base+99 on every machine).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dfl.deploy import plan_schema
from dfl.deploy.plan import build

ROOT = Path(__file__).resolve().parents[2]


def _rel(s: str) -> str:
    """A path inside the repo as a repo-relative POSIX path; anything else unchanged."""
    for prefix in {str(ROOT) + os.sep, ROOT.as_posix() + "/"}:
        if s.startswith(prefix):
            return s[len(prefix):].replace("\\", "/")
    return s


def portable(plan: dict) -> dict:
    """Make every repo path in the plan relative, so each machine resolves it in its own checkout."""
    for n in plan["nodes"]:
        for p in n["procs"]:
            p["argv"] = [_rel(a) for a in p["argv"]]
    meta = plan.get("meta") or {}
    for k in ("config", "scenario"):
        if meta.get(k):
            meta[k] = _rel(str(meta[k]))
    meta["overrides"] = [_rel(o) for o in meta.get("overrides", [])]
    return plan_schema.validate(plan)


def make_plan(config: str, hosts: list[str], overrides: list[str], *, replicas: int = 3,
              scenario: str | None = None, port_base: int = 21000, python: str = "python",
              restart_after: float = 3.0, stamp: str | None = None, live_dashboard: bool = True) -> dict:
    """With `live_dashboard`, machine A's agent also runs the dashboard: it ingests every process's events on
    port base+8 (the plan's obs_addr, so the agents set DFL_OBS_ADDR) and serves the page on base+9, both
    inside the port range the machines already open."""
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    collector = None
    if live_dashboard:
        collector = (f"{{python}} -u -m dfl.obs.dashboard --listen 0.0.0.0:{port_base + 9} --ingest 0.0.0.0:{{port}} "
                     f"--config {_rel(str(Path(config).resolve()))} --replicas {replicas}")
    plan = build(config, hosts, overrides, replicas=replicas, base=port_base,
                 local_root=f"runs/_procs/lan_{stamp}", runs_root=Path("runs"), scenario=scenario, python=python,
                 restart_after=restart_after, stamp=stamp, collector=collector)
    return portable(plan)


def commands(plan: dict, plan_path: str, scenario: str | None, dash_port: int = 8080) -> list[str]:
    """The human instructions: per machine, what to run (from the repo root)."""
    hosts = [n["host"] for n in plan["nodes"]]
    a = hosts[0]
    scen = f" --scenario {scenario}" if scenario else ""
    roles = plan["meta"]["roles"]
    out = [f"plan: {plan_path}   run: {plan['run_id']}",
           f"copy {plan_path} to the same path on every machine (same commit, .venv active, datasets present)", ""]
    for i, h in enumerate(hosts):
        label = chr(ord("A") + i) if i < 26 else str(i)
        out += [f"# machine {label} ({h}): {', '.join(roles[h])}",
                f"python -m dfl.deploy.lan prepare --plan {plan_path}",
                f"python -m dfl.deploy.agent --plan {plan_path} --host {h}", ""]
    out += [f"# machine A ({a}), in another terminal, once every agent is up:",
            f"python -m dfl.deploy.slurm drive --plan {plan_path}{scen} --timeout 7200",
            *(["# live dashboard (started by machine A's agent, every process pushes its events to it):",
               f"#   http://{a}:{int(plan['obs_addr'].rsplit(':', 1)[1]) + 1}/"]
              if plan.get("obs_addr") else
              [f"# optional, dashboard on http://{a}:{dash_port}/ (polls the coordinators; no event push):",
               f"python -m dfl.obs.dashboard --plan {plan_path} --listen 0.0.0.0:{dash_port}"]),
            "# status at any time:",
            f"python -m dfl.chaos.control --plan {plan_path} status", "",
            "# afterwards: every machine",
            f"python -m dfl.deploy.collect push --plan {plan_path} --host <its IP>",
            f"# copy each machine's {plan['shared_root']}/procs/<host>/ to machine A, then on A:",
            f"python -m dfl.deploy.collect merge --plan {plan_path}",
            f"python -m dfl.checkers.post {plan['shared_root']} --skew-ms 50"]
    return out


def prepare(plan_path: str) -> str:
    """This machine's client data for the plan's config (every machine writes all of it: cheap)."""
    from dfl.config import load_config
    from dfl.deploy.local import prepare_data

    meta = plan_schema.load(plan_path)["meta"]
    return prepare_data(load_config(meta["config"], meta["overrides"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="write the plan and print the per-machine commands")
    p.add_argument("--config", required=True)
    p.add_argument("--hosts", nargs="+", required=True, help="machine addresses, A first (A also drives)")
    p.add_argument("--replicas", type=int, default=3)
    p.add_argument("--scenario", default=None)
    p.add_argument("--port-base", type=int, default=21000, help="first of 100 TCP ports used on every machine")
    p.add_argument("--python", default="python", help="interpreter name on the machines (venv active)")
    p.add_argument("--restart-after", type=float, default=3.0)
    p.add_argument("--dash-port", type=int, default=8080, help="only with --no-live-dashboard (polling dashboard)")
    p.add_argument("--no-live-dashboard", action="store_true",
                   help="do not run the event-push dashboard on machine A (port base+9)")
    p.add_argument("--out", default=None, help="default: runs/_plans/lan_<stamp>.json")
    p.add_argument("overrides", nargs="*")
    q = sub.add_parser("prepare", help="write this machine's client data for the plan")
    q.add_argument("--plan", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(prepare(a.plan), flush=True)
        return 0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    scenario = _rel(str(Path(a.scenario).resolve())) if a.scenario else None
    plan = make_plan(a.config, a.hosts, a.overrides, replicas=a.replicas, scenario=a.scenario,
                     port_base=a.port_base, python=a.python, restart_after=a.restart_after, stamp=stamp,
                     live_dashboard=not a.no_live_dashboard)
    out = Path(a.out or ROOT / "runs" / "_plans" / f"lan_{stamp}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    plan_schema.dump(plan, out)
    print("\n".join(commands(plan, _rel(str(out.resolve())), scenario, a.dash_port)), flush=True)
    print(json.dumps({"plan": str(out), "run_id": plan["run_id"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

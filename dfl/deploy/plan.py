"""Turn a host list into a plan.json (schema: dfl.deploy.plan_schema).

    python -m dfl.deploy.plan --config CFG --hosts h0 h1 ... | --slurm  [--replicas 3] [--jobid J]
        [--scenario S] [--local-root DIR] [--runs-root DIR] [--out plan.json] [key=value ...]

Roles (h0..h(n-1) in the given order):
  coordinators r0, r1, r2   on h0, h1, h2 (h[i mod n] with fewer hosts)
  blob nodes   b1, b2       on h3, h4      (h[3 mod n], h[4 mod n])
  clients      round-robin  over h3..h(n-1) (over every host when n <= 3)
  engine, collector, dashboard on h0 (the engine runs in the driver, not as a plan proc)

Every cross-process connection goes through a chaos proxy on the dialing node: for each node,
one link per endpoint that some process on the node dials (coordinator client and Raft ports,
blob ports), and routes[host] maps the endpoint's logical address to 127.0.0.1:<link port>.

Ports: base = 20000 + (jobid % 400) * 100 (a 100-port block per job; DESIGN.md sketched a
10-port stride, too narrow for the links). base+0..2 coordinator client ports, +3..5 Raft,
+6..7 blob nodes, +8 collector, +9 dashboard, +10 agent, +20.. links. When every host is a
loopback address (one machine, e.g. 127.0.0.1..127.0.0.k), agents and links get globally
unique ports instead (agents +10+i).

Node-local state: local_root is the per-run node directory (same string on every node):
  <local_root>/state  deploy.state_dir (Raft logs, client state)   <local_root>/blobs/b1|b2
  <local_root>/run    the coordinators' --run-dir                    <local_root>/logs, obs, routes
shared_root is runs/<run_id> on the shared filesystem (collect push/merge write there).

A --scenario's exact faults are compiled into every process's overrides: its `failpoints` into
chaos.failpoints, its `byzantine` event into attack.* (dfl.chaos.scenario.compile_attack).

Extra keys beyond the frozen schema (ignored by validate): endpoints {proc: {client, raft} |
{blob}}, meta {config, overrides, scenario, replicas, roles, cfg_name, config_sha256}.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dfl.config import config_hash, load_config
from dfl.deploy import plan_schema
from dfl.runs import RUNS_ROOT

COORD_IDS = ("r0", "r1", "r2")


def port_base(jobid: int) -> int:
    return 20000 + (int(jobid) % 400) * 100


def slurm_hosts() -> list[str]:
    nodelist = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST")
    if not nodelist:
        raise SystemExit("SLURM_JOB_NODELIST is not set; pass --hosts")
    out = subprocess.run(["scontrol", "show", "hostnames", nodelist], capture_output=True, text=True, check=True)
    return [h for h in out.stdout.split() if h]


def is_loopback(host: str) -> bool:
    return host == "localhost" or host.startswith("127.")


def assign_roles(hosts: list[str], replicas: int, n_clients: int) -> dict[str, list[str]]:
    """host -> proc names, in start order (blobs, coordinators, clients)."""
    n = len(hosts)
    if n == 0:
        raise ValueError("need at least one host")
    roles: dict[str, list[str]] = {h: [] for h in hosts}
    roles[hosts[3 % n]].append("blob1")
    roles[hosts[4 % n]].append("blob2")
    if replicas:
        for i in range(replicas):
            roles[hosts[i % n]].append(f"coord_r{i}")
    else:
        roles[hosts[0]].append("coordinator")
    pool = hosts[3:] if n > 3 else hosts
    for i in range(n_clients):
        roles[pool[i % len(pool)]].append(f"client{i}")
    return roles


def _q(s: str) -> str:
    """Quote a string for a key=value override (parsed as YAML)."""
    return json.dumps(s)


def build(config: str, hosts: list[str], overrides: list[str] | None = None, *, replicas: int = 3,
          jobid: int = 0, base: int | None = None, local_root: str | None = None, runs_root: str | Path | None = None,
          scenario: str | None = None, python: str | None = None, restart_after: float = 3.0,
          stamp: str | None = None, collector: str | None = None, dashboard: str | None = None) -> dict:
    """Plan for running `config` on `hosts`. collector/dashboard are argv templates (str.format with
    {python}, {port}, {shared_root}, {local_root}, {plan}); the collector's address becomes obs_addr."""
    overrides = list(overrides or [])
    py = python or sys.executable
    config = str(Path(config).resolve())
    base_cfg = load_config(config, overrides)
    n_clients = int(base_cfg["clients"]["n"])
    if replicas not in (0, 3) and replicas > 3:
        raise ValueError("replicas must be 0 (single coordinator) or <= 3")
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    name = f"{base_cfg['name']}_deploy"
    if local_root is None:
        local_root = str(RUNS_ROOT / "_procs" / stamp)
    local_root = Path(local_root).as_posix()
    b = port_base(jobid) if base is None else int(base)
    one_machine = all(is_loopback(h) for h in hosts)

    # ---------------------------------------------------------------- endpoints and config
    roles = assign_roles(hosts, replicas, n_clients)
    host_of = {p: h for h, ps in roles.items() for p in ps}
    endpoints: dict[str, dict[str, str]] = {}
    if replicas:
        for i in range(replicas):
            h = host_of[f"coord_r{i}"]
            endpoints[f"coord_r{i}"] = {"client": f"{h}:{b + i}", "raft": f"{h}:{b + 3 + i}"}
    else:
        endpoints["coordinator"] = {"client": f"{host_of['coordinator']}:{b}"}
    for j, bn in enumerate(("blob1", "blob2")):
        endpoints[bn] = {"blob": f"{host_of[bn]}:{b + 6 + j}"}

    ov = [*overrides, f"name={name}",
          f"deploy.blobs=[{endpoints['blob1']['blob']}, {endpoints['blob2']['blob']}]",
          f"deploy.state_dir={_q(local_root + '/state')}"]
    if replicas:
        reps = [f"{{id: r{i}, client: '{endpoints[f'coord_r{i}']['client']}', "
                f"raft: '{endpoints[f'coord_r{i}']['raft']}'}}" for i in range(replicas)]
        ov.append(f"deploy.replicas=[{', '.join(reps)}]")
    else:
        ov.append(f"deploy.coordinator={endpoints['coordinator']['client']}")
    if scenario is not None:
        from dfl.chaos.scenario import compile_attack
        from dfl.chaos.scenario import load as load_scenario

        sc = load_scenario(scenario)
        if sc.failpoints:
            fps = list(base_cfg["chaos"]["failpoints"] or []) + sc.failpoints
            ov.append(f"chaos.failpoints={json.dumps(fps)}")
        attack = compile_attack(sc)  # a `byzantine` event: exact, in every process's config
        if attack is not None:
            ov.append(f"attack={json.dumps(attack)}")
        ov.append(f"chaos.scenario={_q(Path(scenario).as_posix())}")
    cfg = load_config(config, ov)
    run_id = f"{stamp}_{cfg['name']}_{config_hash(cfg)[:8]}"
    shared_root = (Path(runs_root) if runs_root else RUNS_ROOT) / run_id
    cfg_args = ["--config", config, *ov]

    # ---------------------------------------------------------------- procs
    def restart(policy: str) -> dict:
        if restart_after < 0:
            policy = "never"
        return {"policy": policy, "delay_s": max(0.0, float(restart_after))}

    def proc(pname: str) -> dict:
        if pname.startswith("coord"):
            argv = [py, "-u", "-m", "dfl.coordinator.server", "--run-dir", f"{local_root}/run"]
            if replicas:
                argv += ["--node-id", pname.split("_", 1)[1]]
            return {"name": pname, "role": "coord", "argv": argv + cfg_args, "restart": restart("on_crash"),
                    "env": {}}
        if pname.startswith("blob"):
            peer = endpoints["blob2" if pname == "blob1" else "blob1"]["blob"]
            port = endpoints[pname]["blob"].rpartition(":")[2]
            argv = [py, "-u", "-m", "dfl.blobstore.service", "--port", port,
                    "--root", f"{local_root}/blobs/b{pname[-1]}", "--peers", peer]
            return {"name": pname, "role": "blob", "argv": argv, "restart": restart("on_crash"), "env": {}}
        i = int(pname[len("client"):])
        argv = [py, "-u", "-m", "dfl.client.node", "--index", str(i), *cfg_args]
        return {"name": pname, "role": "client", "argv": argv, "restart": {"policy": "never", "delay_s": 0.0},
                "env": {}}

    nodes = [{"host": h, "agent_port": b + 10 + (i if one_machine else 0), "procs": [proc(p) for p in roles[h]],
              "links": []} for i, h in enumerate(hosts)]
    fmt = {"python": py, "shared_root": shared_root.as_posix(), "local_root": local_root,
           "plan": f"{local_root}/plan.json"}
    obs_addr = None
    for role, tmpl, port in (("collector", collector, b + 8), ("dashboard", dashboard, b + 9)):
        if tmpl:
            argv = [a.format(**fmt, port=port) for a in tmpl.split()]
            nodes[0]["procs"].append({"name": role, "role": role, "argv": argv,
                                      "restart": {"policy": "on_crash", "delay_s": 1.0}, "env": {}})
            if role == "collector":
                obs_addr = f"{hosts[0]}:{port}"

    # ---------------------------------------------------------------- links and routes
    blob_addrs = [("blob1", endpoints["blob1"]["blob"]), ("blob2", endpoints["blob2"]["blob"])]
    coord_names = [p for p in endpoints if p.startswith("coord")]

    def dials(pname: str) -> list[tuple[str, str]]:
        if pname.startswith("client"):
            return [(c, endpoints[c]["client"]) for c in coord_names] + blob_addrs
        if pname.startswith("coord"):
            return [(c, endpoints[c]["raft"]) for c in coord_names if c != pname and "raft" in endpoints[c]] \
                + blob_addrs
        if pname.startswith("blob"):
            return [x for x in blob_addrs if x[0] != pname]
        return []

    routes: dict[str, dict[str, str]] = {}
    next_port = b + 20
    for node in nodes:
        port = next_port if one_machine else b + 20
        table: dict[str, str] = {}
        for p in node["procs"]:
            for dst, addr in dials(p["name"]):
                if addr in table:
                    continue
                node["links"].append({"listen_port": port, "upstream": addr, "dst_name": dst})
                table[addr] = f"127.0.0.1:{port}"
                port += 1
        if one_machine:
            next_port = port
        if table:
            routes[node["host"]] = table
    if (next_port if one_machine else b + 20 + max(len(n["links"]) for n in nodes)) > b + 100:
        raise ValueError("plan needs more than the 100-port block of this job")

    plan = {"run_id": run_id, "local_root": local_root, "shared_root": shared_root.as_posix(),
            "obs_addr": obs_addr, "engine_addr": None, "nodes": nodes, "routes": routes,
            "endpoints": endpoints,
            "meta": {"config": config, "overrides": ov, "scenario": scenario, "replicas": replicas,
                     "roles": roles, "cfg_name": cfg["name"], "config_sha256": config_hash(cfg),
                     "port_base": b, "created": time.time()}}
    return plan_schema.validate(plan)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hosts", nargs="+")
    g.add_argument("--slurm", action="store_true", help="hosts from scontrol show hostnames $SLURM_JOB_NODELIST")
    ap.add_argument("--replicas", type=int, default=3)
    ap.add_argument("--jobid", type=int, default=int(os.environ.get("SLURM_JOB_ID", "0")))
    ap.add_argument("--local-root", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--restart-after", type=float, default=3.0)
    ap.add_argument("--python", default=None)
    ap.add_argument("--collector", default=None, help="argv template, e.g. '{python} -m dfl.obs.collector ...'")
    ap.add_argument("--dashboard", default=None)
    ap.add_argument("--out", default=None, help="default: <local_root>/plan.json")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    hosts = slurm_hosts() if a.slurm else a.hosts
    plan = build(a.config, hosts, a.overrides, replicas=a.replicas, jobid=a.jobid, local_root=a.local_root,
                 runs_root=a.runs_root, scenario=a.scenario, python=a.python, restart_after=a.restart_after,
                 collector=a.collector, dashboard=a.dashboard)
    out = Path(a.out or Path(plan["local_root"]) / "plan.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    plan_schema.dump(plan, out)
    print(json.dumps({"plan": str(out), "run_id": plan["run_id"], "shared_root": plan["shared_root"],
                      "roles": plan["meta"]["roles"]}))


if __name__ == "__main__":
    main(sys.argv[1:])

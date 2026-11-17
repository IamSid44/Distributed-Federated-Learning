"""plan.json: the contract between the multi-node planner (dfl.deploy.plan), the per-node agent
(dfl.deploy.agent) and the chaos engine (dfl.chaos).

    {run_id, local_root, shared_root, obs_addr, engine_addr,
     nodes: [{host, agent_port,
              procs: [{name, role, argv: [...], restart: {policy, delay_s}, env: {}}],
              links: [{listen_port, upstream: "host:port", dst_name}]}],
     routes: {host: {logical_addr: "127.0.0.1:<proxy port>"}}}

`procs[].name` is unique across the plan (chaos targets `proc:<name>`). A link is one chaos proxy
on its node: it listens on `listen_port` and forwards to `upstream` (the logical address of the
proc named `dst_name`). `routes[host]` is what the agent on `host` writes to its DFL_ROUTES file;
every route must point at a link of that host.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, TypedDict

Role = Literal["coord", "blob", "client", "gossip", "dashboard", "collector"]
RestartPolicy = Literal["always", "on_crash", "never"]
ROLES: tuple[str, ...] = ("coord", "blob", "client", "gossip", "dashboard", "collector")
RESTART_POLICIES: tuple[str, ...] = ("always", "on_crash", "never")


class Restart(TypedDict):
    policy: RestartPolicy
    delay_s: float


class Proc(TypedDict):
    name: str
    role: Role
    argv: list[str]
    restart: Restart
    env: dict[str, str]


class Link(TypedDict):
    listen_port: int
    upstream: str          # logical host:port
    dst_name: str          # proc name behind upstream


class Node(TypedDict):
    host: str
    agent_port: int
    procs: list[Proc]
    links: list[Link]


class Plan(TypedDict):
    run_id: str
    local_root: str        # node-local state root (same string on every node)
    shared_root: str       # shared filesystem: runs/<run_id>/ after collect
    obs_addr: str | None   # collector host:port (DFL_OBS_ADDR for every proc), None: no live push
    engine_addr: str | None  # chaos engine control host:port, None: no engine
    nodes: list[Node]
    routes: dict[str, dict[str, str]]


def _err(path: str, msg: str) -> ValueError:
    return ValueError(f"plan{path}: {msg}")


def _need(d: Any, path: str, key: str, types: type | tuple[type, ...]) -> Any:
    if not isinstance(d, dict) or key not in d:
        raise _err(path, f"missing {key!r}")
    v = d[key]
    allowed = types if isinstance(types, tuple) else (types,)
    if not isinstance(v, allowed) or (isinstance(v, bool) and bool not in allowed):
        raise _err(f"{path}.{key}", f"expected {types}, got {type(v).__name__}")
    return v


def _addr(v: Any, path: str) -> None:
    if not isinstance(v, str) or not v.rpartition(":")[0] or not v.rpartition(":")[2].isdigit():
        raise _err(path, f"expected host:port, got {v!r}")


def validate(plan: Any) -> Plan:
    """Check structure and cross references; returns the plan unchanged. Raises ValueError."""
    for k in ("run_id", "local_root", "shared_root"):
        _need(plan, "", k, str)
    for k in ("obs_addr", "engine_addr"):
        v = plan.get(k) if isinstance(plan, dict) else None
        if v is not None:
            _addr(v, f".{k}")
    nodes = _need(plan, "", "nodes", list)
    hosts: set[str] = set()
    names: set[str] = set()
    link_ports: dict[str, set[int]] = {}
    for i, n in enumerate(nodes):
        p = f".nodes[{i}]"
        host = _need(n, p, "host", str)
        if host in hosts:
            raise _err(f"{p}.host", f"duplicate host {host!r}")
        hosts.add(host)
        _need(n, p, "agent_port", int)
        for j, pr in enumerate(_need(n, p, "procs", list)):
            pp = f"{p}.procs[{j}]"
            name = _need(pr, pp, "name", str)
            if name in names:
                raise _err(f"{pp}.name", f"duplicate proc name {name!r}")
            names.add(name)
            if _need(pr, pp, "role", str) not in ROLES:
                raise _err(f"{pp}.role", f"must be one of {ROLES}")
            argv = _need(pr, pp, "argv", list)
            if not argv or not all(isinstance(a, str) for a in argv):
                raise _err(f"{pp}.argv", "must be a non-empty list of strings")
            r = _need(pr, pp, "restart", dict)
            if _need(r, f"{pp}.restart", "policy", str) not in RESTART_POLICIES:
                raise _err(f"{pp}.restart.policy", f"must be one of {RESTART_POLICIES}")
            if _need(r, f"{pp}.restart", "delay_s", (int, float)) < 0:
                raise _err(f"{pp}.restart.delay_s", "must be >= 0")
            env = _need(pr, pp, "env", dict)
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
                raise _err(f"{pp}.env", "keys and values must be strings")
        ports = link_ports.setdefault(host, set())
        for j, ln in enumerate(_need(n, p, "links", list)):
            lp = f"{p}.links[{j}]"
            port = _need(ln, lp, "listen_port", int)
            if port in ports:
                raise _err(f"{lp}.listen_port", f"duplicate listen port {port} on {host}")
            ports.add(port)
            _addr(_need(ln, lp, "upstream", str), f"{lp}.upstream")
            _need(ln, lp, "dst_name", str)
    for i, n in enumerate(nodes):  # dst_name may name a proc on any node, so check after the loop
        for j, ln in enumerate(n["links"]):
            if ln["dst_name"] not in names:
                raise _err(f".nodes[{i}].links[{j}].dst_name", f"no proc named {ln['dst_name']!r}")
    routes = _need(plan, "", "routes", dict)
    for host, table in routes.items():
        if host not in hosts:
            raise _err(f".routes[{host!r}]", "not a host of the plan")
        if not isinstance(table, dict):
            raise _err(f".routes[{host!r}]", "must be a {logical: physical} object")
        for logical, physical in table.items():
            _addr(logical, f".routes[{host!r}] key")
            _addr(physical, f".routes[{host!r}][{logical!r}]")
            if int(physical.rpartition(":")[2]) not in link_ports[host]:
                raise _err(f".routes[{host!r}][{logical!r}]", f"{physical} is not a link listen port on {host}")
    return plan


def load(path: str | Path) -> Plan:
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))


def dump(plan: Plan, path: str | Path) -> None:
    validate(plan)
    Path(path).write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

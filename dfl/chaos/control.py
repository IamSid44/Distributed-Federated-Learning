"""Control plane of a deployment: talk to node agents and ask coordinators who leads.

    python -m dfl.chaos.control --plan PLAN status
    python -m dfl.chaos.control --plan PLAN leader
    python -m dfl.chaos.control --plan PLAN do '{"action": "kill", "target": "leader", "restart_after": 3}'
    python -m dfl.chaos.control --plan PLAN send HOST '{"op": "status"}'
    python -m dfl.chaos.control --plan PLAN heal | shutdown

Agents speak JSON lines over TCP (dfl.deploy.agent). The leader is found by calling GetStatus on
every coordinator at its logical client address, directly, never through a chaos proxy (this
process must not have DFL_ROUTES set), so a partitioned link never hides the leader from us.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from typing import Any

from dfl.deploy import plan_schema


def _split(addr: str) -> tuple[str, int]:
    host, _, port = addr.rpartition(":")
    return host, int(port)


async def request(addr: str, msg: dict, timeout: float = 15.0) -> dict:
    """One JSON request to an agent; raises OSError / TimeoutError when it is unreachable."""
    async def go() -> dict:
        r, w = await asyncio.open_connection(*_split(addr))
        try:
            w.write((json.dumps(msg) + "\n").encode())
            await w.drain()
            line = await r.readline()
            if not line:
                raise ConnectionError(f"agent {addr} closed the connection")
            return json.loads(line)
        finally:
            w.close()
            with contextlib.suppress(Exception):
                await w.wait_closed()

    return await asyncio.wait_for(go(), timeout)


class Cluster:
    """Everything the engine and the driver need to know about a running plan."""

    def __init__(self, plan: dict):
        self.plan = plan_schema.validate(plan)
        self.host_of: dict[str, str] = {}
        self.role_of: dict[str, str] = {}
        for n in plan["nodes"]:
            for p in n["procs"]:
                self.host_of[p["name"]] = n["host"]
                self.role_of[p["name"]] = p["role"]
        self.hosts = [n["host"] for n in plan["nodes"]]
        self.agent_addr = {n["host"]: f"{n['host']}:{n['agent_port']}" for n in plan["nodes"]}
        self.links = [(n["host"], ln) for n in plan["nodes"] for ln in n["links"]]
        ep = plan.get("endpoints") or {}
        self.coord_addr = {name: ep[name]["client"] for name in self.procs("coord") if name in ep}
        self._stubs: dict[str, Any] = {}
        self._ev_pos: dict[str, dict] = {}   # host -> {run dir: byte offset} for coord_events

    # -------------------------------------------------------------- topology
    def procs(self, role: str | None = None, host: str | None = None) -> list[str]:
        return sorted(n for n, r in self.role_of.items()
                      if (role is None or r == role) and (host is None or self.host_of[n] == host))

    def link_ports(self, src_hosts: set[str] | None, dst_names: set[str] | None) -> dict[str, list[int]]:
        """Links (by host) carrying traffic from src_hosts to the procs dst_names (None: any)."""
        out: dict[str, list[int]] = {}
        for host, ln in self.links:
            if (src_hosts is None or host in src_hosts) and (dst_names is None or ln["dst_name"] in dst_names):
                out.setdefault(host, []).append(ln["listen_port"])
        return out

    # -------------------------------------------------------------- agents
    async def call(self, host: str, msg: dict, timeout: float = 15.0) -> dict:
        return await request(self.agent_addr[host], msg, timeout)

    async def call_proc(self, name: str, op: str, **kw) -> dict:
        return await self.call(self.host_of[name], {"op": op, "name": name, **kw})

    async def broadcast(self, msg: dict, timeout: float = 15.0) -> dict[str, dict]:
        async def one(h: str) -> dict:
            try:
                return await self.call(h, msg, timeout)
            except (TimeoutError, OSError, ValueError) as e:
                return {"ok": False, "error": f"{type(e).__name__}: {e}"}

        replies = await asyncio.gather(*(one(h) for h in self.hosts))
        return dict(zip(self.hosts, replies, strict=True))

    async def proc_views(self) -> dict[str, dict]:
        """name -> agent's view {state, rc, pid, starts, ...}; missing when its agent is unreachable."""
        out = {}
        for reply in (await self.broadcast({"op": "status"}, timeout=5.0)).values():
            for p in reply.get("procs", []) if reply.get("ok") else []:
                out[p["name"]] = p
        return out

    async def wait_agents(self, timeout: float = 120.0) -> None:
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        missing = list(self.hosts)
        while missing:
            replies = await self.broadcast({"op": "ping"}, timeout=2.0)
            missing = [h for h, r in replies.items() if not r.get("ok")]
            if not missing:
                return
            if loop.time() > end:
                raise TimeoutError(f"agents not reachable: {missing}")
            await asyncio.sleep(0.5)

    async def set_rule(self, ports: dict[str, list[int]], key: str, rule: dict) -> int:
        n = 0
        for host, pp in ports.items():
            r = await self.call(host, {"op": "set_rule", "key": key, "rule": rule, "ports": pp})
            n += len(r.get("ports", []))
        return n

    async def clear_rule(self, ports: dict[str, list[int]] | None, key: str | None) -> None:
        targets = ports if ports is not None else {h: None for h in self.hosts}
        for host, pp in targets.items():
            msg = {"op": "clear_rule", "key": key, "ports": pp}
            with contextlib.suppress(OSError, asyncio.TimeoutError):
                await self.call(host, msg)

    # -------------------------------------------------------------- coordinators
    async def coord_status(self, timeout: float = 1.0) -> dict[str, dict | None]:
        """GetStatus of every coordinator (None when it does not answer)."""
        import grpc

        from dfl.proto import fl_pb2 as pb
        from dfl.proto import fl_pb2_grpc as rpc

        async def one(name: str, addr: str) -> dict | None:
            stub = self._stubs.get(name)
            if stub is None:
                stub = self._stubs[name] = rpc.CoordinatorStub(grpc.aio.insecure_channel(addr))
            try:
                s = await stub.GetStatus(pb.StatusRequest(), timeout=timeout)
            except grpc.aio.AioRpcError:
                return None
            return {"node_id": s.node_id, "role": s.role, "term": s.term, "leader_id": s.leader_id,
                    "commit_index": s.commit_index, "open_round_id": s.open_round_id,
                    "round_phase": s.round_phase, "model_hash": s.model_hash}

        names = sorted(self.coord_addr)
        res = await asyncio.gather(*(one(n, self.coord_addr[n]) for n in names))
        return dict(zip(names, res, strict=True))

    async def coord_events(self, kinds: list[str] | None = None) -> list[dict]:
        """New coordinator events (coordinator_events.jsonl) since the last call, from the agent of every
        host that runs a coordinator (agent op `events`; it remembers nothing, the offsets live here).
        Hosts whose agent does not answer are skipped and read from the same offset next time."""
        kinds = kinds or ["phase", "became_leader", "failpoint"]
        out: list[dict] = []
        for host in sorted({self.host_of[n] for n in self.procs("coord")}):
            try:
                r = await self.call(host, {"op": "events", "pos": self._ev_pos.get(host), "kinds": kinds}, 5.0)
            except (TimeoutError, OSError, ValueError):
                continue
            if r.get("ok"):
                self._ev_pos[host] = r.get("pos") or {}
                out += r.get("events") or []
        return out

    async def leader(self, statuses: dict[str, dict | None] | None = None) -> tuple[str | None, dict | None]:
        """(proc name, status) of the coordinator that claims leadership in the highest term."""
        st = statuses if statuses is not None else await self.coord_status()
        claims = [(s["term"], n) for n, s in st.items() if s and s["role"] == "leader"]
        if not claims:
            return None, None
        _, name = max(claims)
        return name, st[name]

    async def close(self) -> None:
        self._stubs.clear()


# ------------------------------------------------------------------ CLI
async def _cli(a: argparse.Namespace) -> int:
    plan = plan_schema.load(a.plan)
    c = Cluster(plan)
    if a.cmd == "status":
        st = await c.coord_status()
        views = await c.proc_views()
        for name in sorted(c.role_of):
            v = views.get(name, {})
            extra = st.get(name) or {}
            print(f"{name:<14} {c.host_of[name]:<16} {v.get('state', '?'):<10} rc={v.get('rc')} "
                  f"starts={v.get('starts')} {extra.get('role', '')} {extra.get('term', '')}")
        return 0
    if a.cmd == "leader":
        name, s = await c.leader()
        print(json.dumps({"leader": name, "status": s}))
        return 0 if name else 1
    if a.cmd == "send":
        print(json.dumps(await c.call(a.args[0], json.loads(a.args[1])), indent=1))
        return 0
    if a.cmd == "shutdown":
        print(json.dumps(await c.broadcast({"op": "shutdown"}, timeout=60.0), indent=1))
        return 0
    from dfl.chaos.engine import Engine
    from dfl.chaos.scenario import Scenario, parse_event

    eng = Engine(plan, Scenario(name="manual", seed=0, events=[]), cluster=c, log_path=a.log)
    if a.cmd == "heal":
        await eng.heal()
        return 0
    if a.cmd == "do":
        rec = await eng.fire(parse_event(json.loads(a.args[0]), 0, {"at": 0}), 0)
        print(json.dumps(rec))
        return 0 if rec.get("phase") in ("start", "end") else 1
    raise SystemExit(f"unknown command {a.cmd}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--log", default=None, help="append chaos records here (do/heal)")
    ap.add_argument("cmd", choices=["status", "leader", "send", "do", "heal", "shutdown"])
    ap.add_argument("args", nargs="*")
    return asyncio.run(_cli(ap.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Chaos engine (WS0): run a deployment under a YAML scenario of faults keyed on round and phase.

    python -m dfl.chaos.engine experiments/chaos/mixed.yaml [key=value ...]

Scenario file:

    name: mixed
    config: experiments/e5/base.yaml     # the run config (dotted overrides may follow)
    overrides: [rounds=50]
    replicas: 3
    steps:
      - at: {round: 3, phase: collecting}           # when the leader reaches this point
        do: {netem: {client: 4, delay_ms: 2500}}    # every link leaving client 4
      - at: {round: 5}                              # phase defaults to round_open
        do: {kill: {client: 1}}
      - at: {round: 8, phase: after_aggregated}
        do: {kill: coordinator-leader}              # exact: compiled into a failpoint
      - at: {round: 12}
        do: {partition: leader}                     # cut the leader's Raft links both ways
      - at: {round: 14}
        do: {heal: all}
      - at: {round: 20}
        do: {byzantine: {clients: [3, 4], attack: backdoor, params: {boost: 3.0}}}

Phases are the coordinator's failpoint locations (before_open, after_open, keys, collecting,
after_deadline, unmasking, after_aggregated, after_committed); every leader logs a `phase` event
there, which is what the engine waits on. Nothing here sleeps to fake a fault: network faults
go through a real proxy on each link (dfl.chaos.netproxy), kills are real process kills, and
leader kills at a phase and Byzantine switches are compiled into the run config so they happen
at exactly that point on every run. Afterwards the engine runs checkers C1 to C9 on the run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import yaml

from dfl.chaos.netproxy import Network
from dfl.deploy.local import LocalDeployment, free_port

PHASES = ("before_open", "after_open", "keys", "collecting", "after_deadline", "unmasking", "after_aggregated",
          "after_committed")


def compile_scenario(sc: dict) -> tuple[list[str], list[dict]]:
    """Split steps into config overrides (exact, in-process) and runtime actions (engine)."""
    overrides = [str(o) for o in sc.get("overrides", [])]
    failpoints, runtime, byz = [], [], None
    for step in sc.get("steps", []):
        at, do = step["at"], step["do"]
        if do == "kill: coordinator-leader" or (isinstance(do, dict) and do.get("kill") == "coordinator-leader"):
            failpoints.append({"round": int(at["round"]), "point": at.get("phase", "after_open")})
        elif isinstance(do, dict) and "byzantine" in do:
            b = do["byzantine"]
            byz = {"name": b["attack"], "clients": list(b["clients"]), "start_round": int(at["round"]),
                   "params": b.get("params", {})}
        else:
            runtime.append(step)
    if failpoints:
        overrides.append("chaos.failpoints=" + json.dumps(failpoints))
    if byz:
        overrides.append("attack=" + json.dumps(byz))
    return overrides, runtime


class Engine:
    def __init__(self, scenario: dict, extra: list[str]):
        self.sc = scenario
        overrides, self.steps = compile_scenario(scenario)
        self.dep = LocalDeployment(scenario["config"], [*overrides, *extra], int(scenario.get("replicas", 3)),
                                   float(scenario.get("restart_after", 3.0)))
        self.net = Network()
        self.log_path = self.dep.procdir / "chaos.jsonl"
        self.fired: set[int] = set()
        self.leader: str | None = None
        self.seen: set[tuple[int, str]] = set()
        self._events_pos = 0

    # ---------------------------------------------------------------- network
    async def build_network(self) -> dict[str, dict]:
        """One proxy per directed link; returns each process's DFL_ROUTES environment."""
        routes: dict[str, dict[str, str]] = {}
        coords, blobs, raft = self.dep.coord_addrs(), self.dep.blob_addrs(), self.dep.raft_addrs()
        clients = [f"client{i}" for i in range(self.dep.n_clients())]
        for src in clients:
            for dst, addr in {**coords, **blobs}.items():
                link = await self.net.add(f"{src}->{dst}", free_port(), addr)
                routes.setdefault(src, {})[addr] = link.address
        for src in coords:
            for dst, addr in {**raft, **blobs}.items():
                if dst == src:
                    continue
                link = await self.net.add(f"{src}->{dst}", free_port(), addr)
                routes.setdefault(src, {})[addr] = link.address
        return {name: {"DFL_ROUTES": json.dumps(r)} for name, r in routes.items()}

    # ---------------------------------------------------------------- triggers
    def _poll_events(self) -> None:
        f = self.dep.run_dir / "coordinator_events.jsonl"
        if not f.exists():
            return
        with f.open("rb") as fh:  # binary: byte offsets stay exact whatever the line endings
            fh.seek(self._events_pos)
            for raw in fh:
                if not raw.endswith(b"\n"):
                    break  # a line still being written
                self._events_pos += len(raw)
                if not raw.strip():
                    continue
                e = json.loads(raw)
                if e["event"] == "became_leader":
                    self.leader = f"coord_{e['node']}"
                elif e["event"] == "phase":
                    self.seen.add((int(e["round_id"]), e["point"]))

    def _due(self, at: dict) -> bool:
        """Due once the leader logged (round, phase), or once a later round began (a phase this mode
        never passes through, such as `keys` without SecAgg, must not block the scenario)."""
        r, phase = int(at["round"]), at.get("phase", "after_open")
        return (r, phase) in self.seen or any(rr > r for rr, _ in self.seen)

    def _record(self, step: dict, **kw) -> None:
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": time.time(), "at": step["at"], "do": step["do"], **kw}) + "\n")
        print(f"chaos: at {step['at']} -> {step['do']} {kw or ''}", flush=True)

    def _links(self, target) -> list:
        """'leader': the current leader's Raft links, both directions (it can still reach clients and
        blobs, but not a majority); {node: name}: every link of that process; {client: i}: client i's
        outgoing links; 'partition': the links currently down; 'all'."""
        if target == "leader":
            coords = set(self.dep.raft_addrs())
            n = self.leader
            return [lk for lk in self.net.select(src=n) + self.net.select(dst=n)
                    if set(lk.name.split("->")) <= coords]
        if isinstance(target, dict) and "client" in target:
            return self.net.select(src=f"client{int(target['client'])}")
        if isinstance(target, dict) and "node" in target:
            n = target["node"]
            return self.net.select(src=n) + self.net.select(dst=n)
        if target == "all":
            return list(self.net.links.values())
        if target == "partition":  # whatever is cut right now
            return [lk for lk in self.net.links.values() if lk.faults.down]
        raise ValueError(f"unknown link target {target!r}")

    def apply(self, step: dict) -> None:
        do = step["do"]
        if "netem" in do:
            spec = dict(do["netem"])
            target = {"client": spec.pop("client")} if "client" in spec else {"node": spec.pop("node")}
            for link in self._links(target):
                link.set(**spec)
            self._record(step, links=len(self._links(target)))
        elif "partition" in do:
            links = self._links(do["partition"])
            for link in links:
                link.set(down=True)
            self._record(step, leader=self.leader, links=len(links))
        elif "heal" in do:
            links = self._links(do["heal"])
            for link in links:
                link.heal()
            self._record(step, links=len(links))
        elif "kill" in do:
            k = do["kill"]
            if isinstance(k, dict) and "client" in k:
                name = f"client{int(k['client'])}"
            elif k == "leader-now":
                name = self.leader
            else:
                raise ValueError(f"unknown kill target {k!r}")
            self.dep.kill(name, restart=k == "leader-now")
            self._record(step, killed=name)
        else:
            raise ValueError(f"unknown chaos action {do!r}")

    # ---------------------------------------------------------------- run
    async def run(self, timeout: float) -> int:
        envs = await self.build_network() if self.sc.get("network", True) else {}
        self.dep.start(lambda name: envs.get(name))
        (self.dep.procdir / "scenario.yaml").write_text(yaml.safe_dump(self.sc))
        end = time.monotonic() + timeout
        code = 0
        try:
            while time.monotonic() < end:
                self._poll_events()
                for i, step in enumerate(self.steps):
                    if i not in self.fired and self._due(step["at"]):
                        self.fired.add(i)
                        self.apply(step)
                done, code = self.dep.tick()
                if done:
                    break
                await asyncio.sleep(0.1)  # supervision tick, not a fault
            else:
                print("timeout: coordinators still running", flush=True)
                code = 1
        finally:
            await asyncio.to_thread(self.dep.stop)
            await self.net.stop()
        print(f"run dir: {self.dep.run_dir}", flush=True)
        return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    sc = yaml.safe_load(Path(a.scenario).read_text())
    eng = Engine(sc, a.overrides)
    code = asyncio.run(eng.run(a.timeout))
    if not a.no_check and (eng.dep.run_dir / "meta.json").exists():
        from dfl.checkers import post

        post.main([str(eng.dep.run_dir)])
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

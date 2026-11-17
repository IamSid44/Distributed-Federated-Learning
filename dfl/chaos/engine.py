"""Chaos engine: plays a scenario (dfl.chaos.scenario) against a running deployment.

    python -m dfl.chaos.engine --plan PLAN.json --scenario experiments/chaos/leader_kill.yaml [--log F]

Time zero is the moment a leader is first seen. The engine polls GetStatus on every coordinator
directly (dfl.chaos.control) to know the current leader, term and open round; `leader` and
`follower` targets are resolved at the moment a fault fires. at_phase triggers wait for the
coordinators' `phase` events (round, point), which the node agents read from each node's
coordinator_events.jsonl (agent op `events`); a later round counts as having passed the point.
A `byzantine` event was compiled into the run config by the planner (dfl.chaos.scenario.
compile_attack); when its round comes the engine only logs it, as a zero-length fault.
Faults are carried out by the node agents: kill/pause/resume/restart of processes, and rule
layers on the chaos proxies of the affected links (one layer per fault, keyed by its id, so
reverting one fault never disturbs another). A partition of a target isolates the target's
node: links from other nodes to the node's processes and links from the node to other nodes'
processes. With a single host there is no "other node", so only the links into the target
processes are cut (recorded as `degraded`).

Every fault is logged (runs/<id>/chaos.jsonl) and emitted as a `chaos` event (dfl.obs.emit):
  {t, rel_s, fault_id, phase, action, target, selector, procs, nodes, for_s, event, index, k,
   leader, term, round, links?, params?, restart_after?, replies?, degraded?, detail?, ended_by?}
phase: start (fault injected) | end (reverted after `for`, the killed process is back, or ended
early by heal / resume / restart, see ended_by) | skip (target resolved to nothing) | error.
`target` is the resolved proc name(s), comma-joined; `selector` is what the scenario said. A
restart is instantaneous (start then end); a kill ends when its process is due back (restart_after,
or the agent's restart delay), or stays open while the process is held down, until heal/restart.
The engine also emits `obs` events with dfl.obs.emit.stats() every 5 s and when it stops.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from dfl.chaos.control import Cluster
from dfl.chaos.scenario import Event, Scenario, load, phase_due, rand, round_firings, schedule
from dfl.deploy import plan_schema
from dfl.obs import emit

log = logging.getLogger("dfl.chaos")
OBS_EVERY_S = 5.0
END_KEYS = ("fault_id", "action", "target", "selector", "procs", "nodes", "for_s", "event", "index", "k",
            "links")


class Engine:
    def __init__(self, plan: dict, scenario: Scenario, cluster: Cluster | None = None,
                 log_path: str | Path | None = None, poll_s: float = 0.5):
        self.plan = plan
        self.sc = scenario
        self.cluster = cluster or Cluster(plan)
        self.log_path = Path(log_path) if log_path else None
        self.poll_s = poll_s
        self.t0: float | None = None
        self.n = 0
        self.round: int | None = None
        self.records: list[dict] = []
        self.open: dict[str, dict] = {}            # fault_id -> start record of a fault not yet ended
        self._reverts: dict[str, asyncio.Task] = {}
        self._obs_at = 0.0
        self.phases_seen: set[tuple[int, str]] = set()   # (round, point) of every `phase` event read
        self.phase_round: int | None = None               # highest round of a `phase` event
        self._phase_fired: set[int] = set()

    # -------------------------------------------------------------- logging
    def _log(self, rec: dict) -> dict:
        self.records.append(rec)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        emit.emit("chaos", **rec)
        log.info("chaos %s %s %s %s", rec.get("fault_id"), rec.get("phase"), rec.get("action"),
                 rec.get("target") or rec.get("detail", ""))
        return rec

    def _obs(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._obs_at >= OBS_EVERY_S:
            self._obs_at = now
            emit.emit("obs", **emit.stats())

    def _rel(self) -> float:
        return 0.0 if self.t0 is None else round(time.monotonic() - self.t0, 3)

    def _end(self, fid: str, ended_by: str | None = None, detail: str | None = None) -> dict | None:
        """Log the end of an open fault (once); cancels its pending revert."""
        start = self.open.pop(fid, None)
        if start is None:
            return None
        t = self._reverts.pop(fid, None)
        if t is not None and t is not asyncio.current_task():
            t.cancel()
        rec = {**{k: start[k] for k in END_KEYS if k in start}, "t": time.time(), "rel_s": self._rel(),
               "phase": "end", "leader": None, "term": None, "round": self.round}
        if ended_by:
            rec["ended_by"] = ended_by
        if detail:
            rec["detail"] = detail
        return self._log(rec)

    # -------------------------------------------------------------- targets
    async def resolve(self, sel: str | None, rng, statuses: dict, leader: str | None) -> list[str]:
        c = self.cluster
        if sel is None:
            return []
        coords = c.procs("coord")
        if sel == "leader":
            return [leader] if leader else []
        if sel in ("follower", "followers"):
            fol = [n for n in coords if n != leader]
            if sel == "followers" or not fol:
                return fol
            return [rng.choice(fol)]
        if sel in ("random_client", "clients"):
            clients = c.procs("client")
            if sel == "clients":
                return clients
            views = await c.proc_views()
            alive = [n for n in clients if views.get(n, {}).get("state") == "running"] or clients
            return [rng.choice(alive)] if alive else []
        if sel == "all":
            return sorted(c.role_of)
        kind, _, val = sel.partition(":")
        if kind == "node":
            return c.procs(host=val)
        if kind == "proc":
            return [val] if val in c.role_of else []
        if kind == "role":
            return c.procs(val)
        return []

    def _hosts(self, names: list[str]) -> set[str]:
        return {self.cluster.host_of[n] for n in names}

    def isolate(self, names: list[str]) -> tuple[dict[str, list[int]], bool]:
        """Links to cut to isolate the nodes of `names`; True when degraded to inbound only."""
        c = self.cluster
        inside = self._hosts(names)
        outside = set(c.hosts) - inside
        if not outside:
            return c.link_ports(None, set(names)), True
        local = {n for n in c.role_of if c.host_of[n] in inside}
        ports = c.link_ports(outside, local)
        for h, pp in c.link_ports(inside, set(c.role_of) - local).items():
            ports.setdefault(h, []).extend(pp)
        return ports, False

    # -------------------------------------------------------------- faults
    def _later(self, fid: str, delay: float, undo=None) -> None:
        """End fault `fid` after `delay` s, running `undo` first (None: nothing to undo)."""
        async def go() -> None:
            await asyncio.sleep(delay)
            detail = None
            if undo is not None:
                try:
                    await undo()
                except Exception as e:  # a failed revert is logged, the engine carries on
                    detail = f"revert failed: {type(e).__name__}: {e}"
            self._end(fid, detail=detail)

        self._reverts[fid] = asyncio.ensure_future(go())

    def _set_target(self, rec: dict, names: list[str]) -> None:
        rec["procs"] = names
        rec["target"] = ",".join(names)
        rec["nodes"] = sorted(self._hosts(names)) if names else []

    async def fire(self, ev: Event, k: int) -> dict:
        c = self.cluster
        fid = f"f{self.n}"
        self.n += 1
        rng = rand(self.sc.seed, "target", ev.index, k)
        st = await c.coord_status()
        leader, lst = await c.leader(st)
        rec: dict[str, Any] = {"t": time.time(), "rel_s": self._rel(), "fault_id": fid, "phase": "start",
                               "action": ev.action, "target": "", "selector": ev.target, "src": ev.src,
                               "dst": ev.dst, "for_s": ev.duration, "event": ev.label, "index": ev.index, "k": k,
                               "leader": leader, "term": lst["term"] if lst else None, "round": self.round}
        if ev.at_phase is not None:
            rec["at_phase"] = {"round": ev.at_phase[0], "phase": ev.at_phase[1]}
        try:
            if ev.action == "byzantine":  # already in the config of every process: log it, nothing to inject
                rec.update(target=",".join(f"client{i}" for i in ev.clients or []) or f"fraction {ev.fraction}",
                           for_s=0.0, params={"attack": ev.attack, **ev.params},
                           detail="compiled into the run config (attack.*); clients attack from this round")
                self._log(rec)
                self.open[fid] = rec
                return self._end(fid) or rec
            if ev.action == "heal":
                rec.update(target="all", for_s=0.0)
                self._log(rec)
                await self.heal(log_it=False, by=fid)
                self.open[fid] = rec
                return self._end(fid) or rec
            if ev.action in ("kill", "pause", "restart"):
                await self._proc_fault(ev, rec, fid, rng, st, leader)
            elif ev.action in ("netem", "partition"):
                await self._link_fault(ev, rec, fid, rng, st, leader)
        except Exception as e:  # unreachable agent etc.: record it, never stop the scenario
            rec.update(phase="error", detail=f"{type(e).__name__}: {e}")
        ports = rec.pop("_ports", None)
        self._log(rec)
        if rec["phase"] == "start":
            self.open[fid] = rec
            await self._after_start(ev, rec, fid, ports)
        return rec

    async def _after_start(self, ev: Event, rec: dict, fid: str, ports: dict | None) -> None:
        c = self.cluster
        names = rec.get("procs") or []
        if ev.action == "restart":
            for other, r in list(self.open.items()):  # a restart ends kills / pauses of those procs
                if other != fid and r["action"] in ("kill", "pause") and set(r.get("procs") or []) & set(names):
                    self._end(other, ended_by=fid)
            self._end(fid)
        elif ev.action == "pause" and ev.duration is not None:
            async def undo() -> None:
                for n in names:
                    await c.call_proc(n, "resume")
            self._later(fid, ev.duration, undo)
        elif ev.action == "kill":
            back = self._kill_back_after(names, ev.restart_after)
            if back is not None:
                self._later(fid, back)
        elif ev.action in ("netem", "partition") and ev.duration is not None:
            self._later(fid, ev.duration, lambda: c.clear_rule(ports, fid))

    def _kill_back_after(self, names: list[str], restart_after: float | None) -> float | None:
        """Seconds until the killed procs are due back; None when one stays down."""
        if restart_after is not None:
            return None if restart_after < 0 else restart_after
        delays = []
        for n in self.plan["nodes"]:
            for p in n["procs"]:
                if p["name"] in names:
                    if p["restart"]["policy"] == "never":
                        return None
                    delays.append(float(p["restart"]["delay_s"]))
        return max(delays, default=0.0)

    async def _proc_fault(self, ev: Event, rec: dict, fid: str, rng, st: dict, leader: str | None) -> None:
        c = self.cluster
        names = await self.resolve(ev.target, rng, st, leader)
        self._set_target(rec, names)
        if not names:
            rec.update(phase="skip", detail=f"target {ev.target!r} resolved to nothing")
            return
        replies = {}
        for name in names:
            kw = {"restart_after": ev.restart_after} if ev.action == "kill" else {}
            replies[name] = await c.call_proc(name, ev.action, **kw)
        rec["replies"] = replies
        if ev.action == "kill":
            rec["restart_after"] = ev.restart_after
        if not any(r.get("ok") and "noop" not in r for r in replies.values()):
            rec.update(phase="skip" if all(r.get("ok") for r in replies.values()) else "error",
                       detail="; ".join(str(r.get("noop") or r.get("error")) for r in replies.values()))

    async def _link_fault(self, ev: Event, rec: dict, fid: str, rng, st: dict, leader: str | None) -> None:
        c = self.cluster
        if ev.action == "partition" and ev.target is not None:
            names = await self.resolve(ev.target, rng, st, leader)
            self._set_target(rec, names)
            if not names:
                rec.update(phase="skip", detail=f"target {ev.target!r} resolved to nothing")
                return
            ports, degraded = self.isolate(names)
            if degraded:
                rec["degraded"] = "single host: only links into the target are cut"
            rule = {"partition": ev.mode}
        else:
            src = await self.resolve(ev.src, rng, st, leader) if ev.src else None
            dst = await self.resolve(ev.dst, rng, st, leader) if ev.dst else None
            if (ev.src and not src) or (ev.dst and not dst):
                rec.update(phase="skip", detail="src or dst resolved to nothing")
                return
            src_hosts = None
            if ev.src:
                src_hosts = {ev.src.split(":", 1)[1]} if ev.src.startswith("node:") else self._hosts(src)
            self._set_target(rec, dst if dst is not None else [])
            if dst is None:
                rec["target"] = "*"
            rec.update(src_procs=src, src_nodes=sorted(src_hosts) if src_hosts else None)
            ports = c.link_ports(src_hosts, set(dst) if dst is not None else None)
            rule = dict(ev.params) if ev.action == "netem" else {"partition": ev.mode}
        rec.update(params=rule, links={h: sorted(p) for h, p in ports.items()})
        if not ports:
            rec.update(phase="skip", detail="no link matches")
            return
        rec["n_links"] = await c.set_rule(ports, fid, rule)
        rec["_ports"] = ports

    async def heal(self, log_it: bool = True, by: str | None = None) -> None:
        """Clear every fault layer (the baseline stays), resume paused and start held-down
        processes, and end every open fault."""
        c = self.cluster
        await c.clear_rule(None, None)
        views = await c.proc_views()
        touched = []
        for n, v in sorted(views.items()):
            op = {"paused": "resume", "down": "start"}.get(v.get("state"))
            if op:
                with contextlib.suppress(OSError, asyncio.TimeoutError):
                    await c.call_proc(n, op)
                touched.append(n)
        heal_id = by
        if log_it:
            heal_id = f"f{self.n}"
            self.n += 1
            rec = {"t": time.time(), "rel_s": self._rel(), "fault_id": heal_id, "phase": "start",
                   "action": "heal", "target": "all", "selector": None, "procs": touched, "for_s": 0.0,
                   "round": self.round}
            self._log(rec)
        for fid in list(self.open):
            if fid != by:
                self._end(fid, ended_by=heal_id)
        if log_it:
            self.open[heal_id] = rec
            self._end(heal_id)

    # -------------------------------------------------------------- main loop
    async def _poll_round(self) -> list:
        """Track the leader's open round; returns the round-based firings it crossed."""
        try:
            st = await self.cluster.coord_status()
        except Exception:
            return []
        _, s = await self.cluster.leader(st)
        if not s or not s["round_phase"]:
            return []
        r = int(s["open_round_id"])
        prev = -1 if self.round is None else self.round
        if r <= prev:
            return []
        self.round = r
        return round_firings(self.sc, prev, r)

    async def _poll_phases(self) -> list[Event]:
        """Read new coordinator `phase` events (through the agents); return the at_phase events now due."""
        pending = [e for e in self.sc.events if e.at_phase is not None and e.index not in self._phase_fired]
        if not pending:
            return []
        try:
            recs = await self.cluster.coord_events()
        except Exception:  # an agent that is down or too old to know `events`: rounds still advance it
            recs = []
        for r in recs:
            if r.get("event") != "phase":
                continue
            try:
                rid = int(r["round_id"])
            except (KeyError, TypeError, ValueError):
                continue
            self.phases_seen.add((rid, str(r.get("point"))))
            self.phase_round = rid if self.phase_round is None else max(self.phase_round, rid)
        top = max((x for x in (self.phase_round, self.round) if x is not None), default=None)
        due = [e for e in pending if phase_due(e, self.phases_seen, top)]
        self._phase_fired.update(e.index for e in due)
        return due

    async def run(self, stop: asyncio.Event | None = None, start_timeout: float = 900.0) -> list[dict]:
        stop = stop or asyncio.Event()
        c = self.cluster
        end = time.monotonic() + start_timeout
        while not stop.is_set():
            self._obs()
            name, _ = await c.leader()
            if name:
                break
            if time.monotonic() > end:
                self._log({"t": time.time(), "rel_s": 0.0, "fault_id": None, "phase": "error",
                           "detail": "no leader appeared; scenario not started"})
                self._obs(force=True)
                return self.records
            await asyncio.sleep(self.poll_s)
        self.t0 = time.monotonic()
        if self.sc.baseline is not None:
            rule = self.sc.baseline.to_dict()
            ports = c.link_ports(None, None)
            n = await c.set_rule(ports, "baseline", rule)
            self._log({"t": time.time(), "rel_s": 0.0, "fault_id": "baseline", "action": "netem",
                       "phase": "start", "target": "*", "selector": "baseline", "params": rule, "n_links": n,
                       "for_s": None})
        timed = deque(schedule(self.sc))
        events = {e.index: e for e in self.sc.events}
        has_rounds = any(e.round_based for e in self.sc.events)
        next_poll = 0.0
        try:
            while not stop.is_set():
                self._obs()
                rel = time.monotonic() - self.t0
                if self.sc.duration_s is not None and rel > self.sc.duration_s:
                    timed.clear()
                    has_rounds = False
                while timed and timed[0].t <= rel:
                    f = timed.popleft()
                    await self.fire(events[f.index], f.k)
                if has_rounds and rel >= next_poll:
                    next_poll = rel + self.poll_s
                    for f in await self._poll_round():
                        await self.fire(events[f.index], f.k)
                    for ev in await self._poll_phases():
                        await self.fire(ev, 0)
                wait = self.poll_s
                if timed:
                    wait = min(wait, max(0.0, timed[0].t - (time.monotonic() - self.t0)))
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), max(0.01, wait))
        finally:
            for t in list(self._reverts.values()):
                t.cancel()
            with contextlib.suppress(Exception):
                await asyncio.shield(self.heal())
            self._obs(force=True)
            emit.flush(1.0)
        return self.records


async def _main(a: argparse.Namespace) -> None:
    plan = plan_schema.load(a.plan)
    log_path = a.log or Path(plan["shared_root"]) / "chaos.jsonl"
    eng = Engine(plan, load(a.scenario), log_path=log_path)
    await eng.run()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--log", default=None, help="default: <shared_root>/chaos.jsonl")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_main(a))


if __name__ == "__main__":
    main(sys.argv[1:])

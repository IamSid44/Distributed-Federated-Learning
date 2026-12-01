"""Live event collector: ingests emit() records, keeps a LiveState, runs the live checkers.

    python -m dfl.obs.collector --listen 0.0.0.0:7900 [--plan plan.json] [--status r0=host:port]
                                [--config CFG | --k K] [--prom 9100] [--out live_checks.json]
    python -m dfl.obs.collector --replay runs/<id> [--state-dir DIR] [--compare-post] [--out FILE]

Sources:
  * TCP: newline-delimited JSON from dfl.obs.emit (processes started with DFL_OBS_ADDR=host:port).
  * --replay: an existing run directory, rebuilt into one timestamp-ordered stream: the emit
    files (<run>/obs/*.jsonl, <state>/obs/*.jsonl, procs/**/obs/*.jsonl), and for anything those
    do not cover the legacy files: coordinator_events*.jsonl (coord), submissions*.jsonl (audit),
    <state>/clients/*.jsonl (client), metrics.jsonl (metrics), and `applied` events synthesized
    from each replica's Raft log (timestamps interpolated between anchors such as audit rows and
    round_committed events). So runs made before the emit hooks existed replay too.
  * GetStatus polling of coordinator replicas at 2 Hz (--status, or the coord procs of --plan);
    each change becomes a `status` event.

API for the dashboard (WP13b):
  state = LiveState(checks)            state.snapshot() -> dict (JSON-safe)
  col = Collector(state)               col.ingest(rec) -> diff | None (sync)
  await col.serve(host, port)          await col.replay(run_dir, speed=None)
  async for msg in col.subscribe():    first a {"type": "snapshot", ...}, then {"type": "diff", ...};
                                       a subscriber that falls behind gets a fresh snapshot instead
  A diff is {"type": "diff", "seq", "ts", "event", "set": {section: {key: value}},
  "append": {"accuracy": [...]}}: for each section in "set", state[section][key] = value
  ("cluster" is replaced as a whole); for each list in "append", extend it.

Attacks: given the run config (LiveState(cfg=...) or configure(cfg); a replay reads the run's
config.yaml), cluster["attack"] is {name, start_round, malicious: [client ids]} (the attackers
dfl.plugins.attacks.malicious_indices picks, the same set the deployed clients use), every client
node of that set carries "malicious": true, and each accuracy point and round carries the metrics
row's backdoor attack success rate `asr` (None when the run has no backdoor).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import sys
import time
from collections import Counter, deque
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from dfl.obs.live_checks import FAIL, Limits, LiveChecks, compare_with_post, contributing_inputs, summary_table

log = logging.getLogger("dfl.obs.collector")

PHASE_RANK = {"keys": 0, "collecting": 1, "survivors_committed": 2, "aggregated": 3, "committed": 4, "aborted": 4}
KIND_PHASE = {"survivors": "survivors_committed", "aggregated": "aggregated", "committed": "committed",
              "aborted": "aborted"}
STREAM_ROLE = {"raft": "coord", "applied": "coord", "coord": "coord", "audit": "coord", "metrics": "coord",
               "status": "coord", "client": "client", "swim": "gossip", "gossip": "gossip"}
# tie-break for equal timestamps in a replay: a commit is applied before it is reported
STREAM_ORDER = {"raft": 0, "applied": 1, "coord": 2, "audit": 3, "client": 4, "metrics": 5}
RECENT = 200
LINE_LIMIT = 16 * 1024 * 1024


def _int(x: Any) -> int | None:
    try:
        return None if x is None else int(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- normalization
def _guess_stream(rec: dict) -> str:
    if "event" in rec:
        return "coord"
    if "fence_term" in rec and "status" in rec:
        return "audit"
    if "kind" in rec and "client_id" in rec:
        return "client"
    if "outcome" in rec:
        return "metrics"
    return "unknown"


def normalize(rec: Any, stream: str | None = None, ts: float | None = None) -> dict | None:
    """Canonical event {ts, node, stream, ...} from an emit record or a legacy JSONL row."""
    if not isinstance(rec, dict):
        return None
    ev = dict(rec)
    ev["stream"] = str(ev.get("stream") or stream or _guess_stream(ev))
    t = ev.get("ts", ev.get("t", ts))
    try:
        ev["ts"] = float(t) if t is not None else time.time()
    except (TypeError, ValueError):
        ev["ts"] = time.time()
    if not ev.get("node"):
        ev["node"] = ev.get("client_id") or ev.get("leader") or ev.get("backfilled_by") or "?"
    ev["node"] = str(ev["node"])
    return ev


# ---------------------------------------------------------------- replay
def _jsonl(path: Path) -> list[dict]:
    from dfl.checkers.post import _jsonl as post_jsonl

    try:
        return post_jsonl(path)
    except (json.JSONDecodeError, UnicodeDecodeError):  # a torn last line from a killed process
        out = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                if line.strip():
                    out.append(json.loads(line))
        return out


def _state_dir(run_dir: Path, cfg: dict, state_dir: str | Path | None) -> Path | None:
    cands = [Path(state_dir)] if state_dir else []
    cands += [run_dir / "state", Path((cfg.get("deploy") or {}).get("state_dir") or "")]
    return next((c for c in cands if str(c) not in ("", ".") and c.is_dir()), None)


def _raft_logs(sd: Path) -> dict[str, list[tuple[int, bytes]]]:
    """Each replica's on-disk log, read by dfl.checkers.post (also the single-node log)."""
    from dfl.checkers.post import RunView

    return RunView._read_logs(SimpleNamespace(state_dir=sd))


def _synth_applied(logs: dict[str, list[tuple[int, bytes]]], skip: set[str], events: list[dict]) -> list[dict]:
    """`applied` events for replicas with no emit file, replayed from their Raft logs. Only
    the majority prefix (what committed) counts; timestamps come from anchors in `events`."""
    from dfl.checkers.post import RunView
    from dfl.coordinator.state import RoundStateMachine
    from dfl.proto import fl_pb2 as pb

    committed = RunView._majority_prefix(SimpleNamespace(logs=logs))
    if not committed:
        return []
    # anchors: index -> a wall-clock time at which that entry was known to be committed
    accept_t = {(e.get("round_id"), e.get("client_id")): e["ts"] for e in events
                if e["stream"] == "audit" and e.get("status") == "ACCEPTED"}
    commit_t, fail_t, unmask = {}, {}, []
    for e in events:
        if e["stream"] != "coord":
            continue
        if e.get("event") == "round_committed":
            commit_t.setdefault(e.get("round_id"), e["ts"])
        elif e.get("event") == "failpoint":
            fail_t.setdefault((e.get("round_id"), e.get("point")), e["ts"])
        elif e.get("event") == "unmask_request_sent" and _int(e.get("applied_index")):
            unmask.append((int(e["applied_index"]), e["ts"]))
    anchors: dict[int, float] = {}
    cmds: dict[int, Any] = {}
    for i, (_term, raw) in enumerate(committed, 1):
        if not raw:
            continue
        c = pb.RoundCommand.FromString(raw)
        cmds[i] = c
        kind = c.WhichOneof("cmd")
        body = getattr(c, kind) if kind else None
        t = None
        if kind == "accept":
            t = accept_t.get((body.round_id, body.client_id))
        elif kind == "committed":
            t = commit_t.get(body.round_id)
        elif kind == "open" and body.opened_unix_ms:
            t = body.opened_unix_ms / 1000.0
        elif kind == "chaos":
            t = fail_t.get((body.round_id, body.point))
        if t is not None:
            anchors[i] = t
    for idx, t in unmask:
        anchors[idx] = min(anchors.get(idx, t), t)
    ts = _interpolate(anchors, len(committed), events)

    out = []
    for node, entries in sorted(logs.items()):
        if node in skip:
            continue
        sm = RoundStateMachine()
        for i, entry in enumerate(entries[: len(committed)], 1):
            if entry != committed[i - 1]:
                break  # this replica diverges here: it never applied the rest
            c = cmds.get(i)
            kind = c.WhichOneof("cmd") if c is not None else "noop"
            ok = sm.apply(i, c) if c is not None else True
            body = getattr(c, kind) if c is not None else None
            rid = getattr(body, "round_id", None) if body is not None else None
            r = sm.rounds.get(rid) if rid is not None else None
            ev = {"ts": ts[i - 1], "node": node, "stream": "applied", "index": i, "kind": kind, "round": rid,
                  "ok": ok, "model_hash": sm.model_hash, "deadline": r.deadline_unix_ms if r else None,
                  "phase": r.phase.value if r else None, "synthetic": True}
            if kind in ("keys", "survivors"):
                ev["group"] = body.group_id
            if kind == "open" and r is not None:
                ev["secagg"] = r.secagg
            if kind == "committed" and ok and r is not None:
                ev["inputs"] = contributing_inputs(r)
            out.append(ev)
    return out


def _interpolate(anchors: dict[int, float], n: int, events: list[dict]) -> list[float]:
    """Monotone timestamps for indices 1..n, linear between anchors."""
    if not anchors:
        t0 = min((e["ts"] for e in events), default=0.0)
        return [t0 + i * 1e-3 for i in range(n)]
    pts = sorted(anchors.items())
    out, j = [], 0
    for i in range(1, n + 1):
        while j < len(pts) and pts[j][0] < i:
            j += 1
        if j < len(pts) and pts[j][0] == i:
            t = pts[j][1]
        elif j == 0:
            t = pts[0][1]
        elif j >= len(pts):
            t = pts[-1][1]
        else:
            (i0, t0), (i1, t1) = pts[j - 1], pts[j]
            t = t0 + (t1 - t0) * (i - i0) / (i1 - i0)
        out.append(t)
    for i in range(1, n):  # anchors from different leaders' clocks may disagree slightly
        out[i] = max(out[i], out[i - 1])
    return out


def load_run(run_dir: str | Path, state_dir: str | Path | None = None) -> tuple[list[dict], dict]:
    """(timestamp-ordered events, config) reconstructed from a run directory."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) if (run_dir / "config.yaml").exists() else {}
    sd = _state_dir(run_dir, cfg, state_dir)
    obs_files = {p.resolve() for p in run_dir.glob("**/obs/*.jsonl")}
    if sd is not None:
        obs_files |= {p.resolve() for p in sd.glob("**/obs/*.jsonl")}
    events: list[dict] = []
    for p in sorted(obs_files):
        events += [e for e in (normalize(r) for r in _jsonl(p)) if e is not None]
    have = {(e["stream"], e["node"]) for e in events}

    def legacy(paths, stream):
        for p in paths:
            for r in _jsonl(p):
                e = normalize(r, stream)
                if e is not None and (stream, e["node"]) not in have:
                    events.append(e)

    legacy(sorted(run_dir.glob("coordinator_events*.jsonl")), "coord")
    legacy(sorted(run_dir.glob("submissions*.jsonl")), "audit")
    if sd is not None:
        legacy(sorted((sd / "clients").glob("*.jsonl")), "client")
    # metrics rows carry no wall time: they are stamped with their round's close, after it
    rows: dict[int, dict] = {}
    for r in _jsonl(run_dir / "metrics.jsonl"):
        rid = _int(r.get("round_id"))
        if rid is not None and (rid not in rows or ("backfilled_by" in rows[rid] and "backfilled_by" not in r)):
            rows[rid] = r
    if sd is not None:
        appl = {n for s, n in have if s == "applied"}
        try:
            events += _synth_applied(_raft_logs(sd), appl, events)
        except Exception as e:  # unreadable logs: the checks that need them go inconclusive
            log.warning("cannot replay Raft logs in %s: %s", sd, e)
    if not any(s == "metrics" for s, _ in have):
        closes: dict[int, float] = {}
        for e in events:
            rid = _int(e.get("round") if e["stream"] == "applied" else e.get("round_id"))
            if rid is None:
                continue
            if (e["stream"] == "applied" and e.get("kind") in ("committed", "aborted")) or \
                    (e["stream"] == "coord" and e.get("event") == "round_committed"):
                closes[rid] = min(closes.get(rid, e["ts"]), e["ts"])
        last = max((e["ts"] for e in events), default=0.0)
        for rid, r in sorted(rows.items()):
            near = closes.get(rid, max((e["ts"] for e in events if _int(e.get("round_id")) == rid), default=last))
            events.append(normalize(r, "metrics", ts=near + 1e-6))
    events.sort(key=lambda e: (e["ts"], STREAM_ORDER.get(e["stream"], 9)))
    return events, cfg


# ---------------------------------------------------------------- live state
class LiveState:
    """What the dashboard shows. `apply(ev)` returns the diff that event caused."""

    def __init__(self, checks: LiveChecks | None = None, clock: str = "wall", cfg: dict | None = None):
        self.checks = checks or LiveChecks()
        self.clock = clock               # "wall": now = time.time(); "event": now = latest event ts
        self.seq = 0
        self.run_id: str | None = None
        self.nodes: dict[str, dict] = {}
        self.rounds: dict[int, dict] = {}
        self.accuracy: list[dict] = []
        self.submit_status: Counter = Counter()
        self.stream_counts: Counter = Counter()
        self.round_durations: list[tuple[int, float]] = []
        self.commit_index = 0
        self.bad_lines = 0
        self.recent: deque[dict] = deque(maxlen=RECENT)
        self._checks_last: dict[str, tuple] = {}
        self._faults_last: dict[str, tuple] = {}
        self.attack: dict | None = None
        self.malicious: set[str] = set()
        if cfg:
            self.configure(cfg)

    def configure(self, cfg: dict) -> None:
        """Take the attacker set from the run config (no-op without an attack)."""
        ac = (cfg or {}).get("attack") or {}
        if not ac or ac.get("name", "none") == "none":
            return
        from dfl.data.split import client_id
        from dfl.plugins.attacks import malicious_indices

        n = int(cfg["clients"]["n"])
        idx = sorted(malicious_indices(ac, n, int(cfg.get("seed", 0))))
        self.attack = {"name": ac["name"], "start_round": int(ac.get("start_round") or 0),
                       "malicious": [client_id(i) for i in idx]}
        self.malicious = {client_id(i) for i in idx} | {f"client{i}" for i in idx}
        for name, n in self.nodes.items():
            if name in self.malicious:
                n["malicious"] = True

    # -------------------------------------------------- helpers
    def now(self) -> float:
        lt = self.checks.live.last_ts or 0.0
        return max(lt, time.time()) if self.clock == "wall" else lt

    @property
    def live(self):
        return self.checks.live

    def _node(self, name: str, ts: float) -> dict:
        n = self.nodes.get(name)
        if n is None:
            n = self.nodes[name] = {"node": name, "kind": None, "role": None, "term": None, "leader": None,
                                    "applied_index": 0, "alive": None, "reachable": None, "last_seen": ts,
                                    "events": 0, "status": None, "round_id": None, "dropped": 0}
            if name in self.malicious:
                n["malicious"] = True
        return n

    def _round(self, rid: int) -> dict:
        r = self.rounds.get(rid)
        if r is None:
            r = self.rounds[rid] = {"round_id": rid, "phase": None, "timeline": [], "secagg": None,
                                    "deadline_ms": None, "accepted": [], "submits": {}, "outcome": None,
                                    "model_hash": None, "inputs": None, "test_acc": None, "test_loss": None,
                                    "asr": None, "bytes_up": None, "bytes_down": None, "ctrl_bytes": None,
                                    "cum_bytes": None,
                                    "duration_s": None, "abort_reason": None, "opened_ts": None,
                                    "closed_ts": None}
        return r

    def _phase(self, r: dict, phase: str | None, ts: float, dirty: set) -> None:
        if phase not in PHASE_RANK:
            return
        cur = r["phase"]
        if cur is not None and (PHASE_RANK[phase] <= PHASE_RANK[cur] or cur in ("committed", "aborted")):
            return
        r["phase"] = phase
        r["timeline"].append({"phase": phase, "ts": ts})
        if r["opened_ts"] is None and phase in ("keys", "collecting"):
            r["opened_ts"] = ts
        if phase in ("committed", "aborted"):
            r["outcome"] = "commit" if phase == "committed" else "abort"
            r["closed_ts"] = ts
            if r["opened_ts"] is not None and r["duration_s"] is None:
                r["duration_s"] = ts - r["opened_ts"]
                self.round_durations.append((r["round_id"], r["duration_s"]))
        dirty.add(r["round_id"])

    # -------------------------------------------------- apply
    def apply(self, ev: dict) -> dict:
        self.seq += 1
        s, ts, name = ev["stream"], ev["ts"], ev["node"]
        self.stream_counts[s] += 1
        dirty_nodes, dirty_rounds, append = {name}, set(), []
        n = self._node(name, ts)
        n["last_seen"], n["events"] = max(n["last_seen"], ts), n["events"] + 1
        n["kind"] = n["kind"] or STREAM_ROLE.get(s)
        if s != "status" and n["kind"] == "coord":
            n["alive"] = True if n["alive"] is None else n["alive"]
        if ev.get("run_id") and not self.run_id:
            self.run_id = str(ev["run_id"])

        rid = _int(ev.get("round") if s == "applied" else ev.get("round_id"))
        if s in ("raft", "status"):
            for k in ("role", "term", "leader"):
                if ev.get(k) is not None:
                    n[k] = ev[k]
            if s == "status":
                n["reachable"] = ev.get("reachable", True)
                if ev.get("commit_index") is not None:
                    n["applied_index"] = max(n["applied_index"], int(ev["commit_index"]))
        elif s == "coord":
            e = ev.get("event")
            if e == "became_leader":
                n["role"], n["term"] = "leader", ev.get("term")
            elif e == "lost_leadership":
                n["role"] = "follower"
            elif e == "failpoint":
                n["alive"], n["role"] = False, None
            elif e == "round_committed" and rid is not None:
                self._phase(self._round(rid), "committed", ts, dirty_rounds)
            elif e == "resume_round" and rid is not None:
                self._phase(self._round(rid), ev.get("phase"), ts, dirty_rounds)
        elif s == "applied":
            idx = _int(ev.get("index"))
            if idx is not None:
                n["applied_index"] = max(n["applied_index"], idx)
                self.commit_index = max(self.commit_index, idx)
            if rid is not None and ev.get("ok", True):
                r = self._round(rid)
                if ev.get("deadline"):
                    r["deadline_ms"] = max(r["deadline_ms"] or 0, int(ev["deadline"]))
                if ev.get("kind") == "open":
                    r["secagg"] = ev.get("secagg", ev.get("phase") == "keys")
                if ev.get("kind") == "committed":
                    r["model_hash"] = ev.get("model_hash")
                    r["inputs"] = ev.get("inputs", r["inputs"])
                self._phase(r, ev.get("phase") or KIND_PHASE.get(ev.get("kind")), ts, dirty_rounds)
                dirty_rounds.add(rid)
        elif s == "audit":
            status = str(ev.get("status"))
            self.submit_status[status] += 1
            if rid is not None:
                r = self._round(rid)
                r["submits"][status] = r["submits"].get(status, 0) + 1
                cid = str(ev.get("client_id"))
                if status == "ACCEPTED" and cid not in r["accepted"]:
                    r["accepted"].append(cid)
                self._phase(r, "collecting", ts, dirty_rounds)
                dirty_rounds.add(rid)
            if ev.get("client_id") is not None:
                c = self._node(str(ev["client_id"]), ts)
                c["kind"], c["status"], c["round_id"] = "client", status, rid
                dirty_nodes.add(c["node"])
        elif s == "metrics" and rid is not None:
            r = self._round(rid)
            outcome = ev.get("outcome")
            for k in ("test_acc", "test_loss", "abort_reason", "asr", "bytes_up", "bytes_down", "ctrl_bytes",
                      "cum_bytes"):
                if ev.get(k) is not None:
                    r[k] = ev[k]
            if ev.get("contributing") is not None:
                r["inputs"] = ev["contributing"]
            if outcome in ("commit", "abort"):
                self._phase(r, "committed" if outcome == "commit" else "aborted", ts, dirty_rounds)
                if r["duration_s"] is None and ev.get("round_time_s") is not None:
                    r["duration_s"] = float(ev["round_time_s"])
                    self.round_durations.append((rid, r["duration_s"]))
            if ev.get("test_acc") is not None:
                pt = {"round_id": rid, "ts": ts, "test_acc": ev["test_acc"], "test_loss": ev.get("test_loss"),
                      "asr": ev.get("asr")}
                self.accuracy.append(pt)
                append.append(pt)
            dirty_rounds.add(rid)
        elif s == "client":
            n["kind"] = "client"
            n["status"] = ev.get("status") or ev.get("kind")
            n["round_id"] = rid if rid is not None else n["round_id"]
        elif s == "proc":
            what = str(ev.get("event") or ev.get("kind") or "").lower()
            pname = str(ev.get("proc") or ev.get("name") or name)
            p = self._node(pname, ts)
            p["kind"] = p["kind"] or ev.get("role")
            p["alive"] = "paused" if what in ("pause", "paused") else what in (
                "start", "started", "spawn", "restart", "restarted", "resume", "resumed", "running")
            dirty_nodes.add(pname)
        elif s == "obs" and ev.get("dropped") is not None:
            n["dropped"] = max(n["dropped"], int(ev["dropped"]))

        self.checks.observe(ev)
        self.recent.append(ev)
        return self._diff(ev, dirty_nodes, dirty_rounds, append)

    # -------------------------------------------------- views
    def cluster(self) -> dict:
        lv, now = self.live, self.now()
        open_r = max((r for r in self.rounds.values() if r["outcome"] is None and r["phase"]), default=None,
                     key=lambda r: r["round_id"])
        return {"run_id": self.run_id, "now": now, "seq": self.seq,
                "term": max([lv.max_term] + [n["term"] or 0 for n in self.nodes.values() if n["kind"] == "coord"]),
                "leader": lv.leader[0] if lv.leader else None, "leader_term": lv.leader[1] if lv.leader else None,
                "leader_since": lv.leader_since,
                "leaderless_s": (now - lv.leaderless_since) if lv.leaderless_since is not None else 0.0,
                "commit_index": self.commit_index, "committed_rounds": len(lv.commits),
                "aborted_rounds": len(lv.aborts), "open_round": open_r["round_id"] if open_r else None,
                "open_phase": open_r["phase"] if open_r else None, "finished": lv.finished_ts is not None,
                "elections": lv.elections, "submit_status": dict(self.submit_status),
                "events": sum(self.stream_counts.values()), "streams": dict(self.stream_counts),
                "dropped": sum(self.checks.drops.values()), "bad_lines": self.bad_lines,
                "faults_active": [f.id for f in lv.active_faults(now)], "attack": self.attack}

    def faults(self) -> dict[str, dict]:
        now = self.now()
        return {f.id: {"id": f.id, "kind": f.kind, "target": f.target, "start": f.start, "end": f.end,
                       "active": f.active(now), "recovered_at": f.recovered_at, "recovery_s": f.recovery_s,
                       "source": f.source} for f in self.live.faults.values()}

    def check_results(self) -> dict[str, dict]:
        return self.checks.results(self.now())

    def snapshot(self) -> dict:
        res = self.check_results()
        self._checks_last = {k: (v["status"], v["detail"]) for k, v in res.items()}
        f = self.faults()
        self._faults_last = {k: (v["active"], v["end"], v["recovered_at"]) for k, v in f.items()}
        return {"type": "snapshot", "seq": self.seq, "ts": self.now(), "cluster": self.cluster(),
                "nodes": {k: dict(v) for k, v in self.nodes.items()},
                "rounds": {str(k): _copy_round(v) for k, v in sorted(self.rounds.items())},
                "accuracy": list(self.accuracy), "faults": f, "checks": res, "recent": list(self.recent)}

    def _diff(self, ev: dict, nodes: set, rounds: set, append: list) -> dict:
        res = self.check_results()
        changed = {k: v for k, v in res.items() if self._checks_last.get(k) != (v["status"], v["detail"])}
        self._checks_last.update({k: (v["status"], v["detail"]) for k, v in changed.items()})
        f = self.faults()
        fchanged = {k: v for k, v in f.items() if self._faults_last.get(k) != (v["active"], v["end"],
                                                                                 v["recovered_at"])}
        self._faults_last.update({k: (v["active"], v["end"], v["recovered_at"]) for k, v in fchanged.items()})
        put: dict[str, Any] = {"cluster": self.cluster(),
                               "nodes": {k: dict(self.nodes[k]) for k in nodes if k in self.nodes}}
        if rounds:
            put["rounds"] = {str(k): _copy_round(self.rounds[k]) for k in rounds}
        if changed:
            put["checks"] = changed
        if fchanged:
            put["faults"] = fchanged
        out = {"type": "diff", "seq": self.seq, "ts": ev["ts"], "event": ev, "set": put}
        if append:
            out["append"] = {"accuracy": append}
        return out


def _copy_round(r: dict) -> dict:
    return {**r, "timeline": list(r["timeline"]), "accepted": sorted(r["accepted"]), "submits": dict(r["submits"])}


# ---------------------------------------------------------------- collector
class Collector:
    def __init__(self, state: LiveState | None = None, metrics: Any = None, sub_queue: int = 1000):
        self.state = state or LiveState()
        self.metrics = metrics
        self.sub_queue = sub_queue
        self._subs: set[asyncio.Queue] = set()
        self._server: asyncio.base_events.Server | None = None
        self._tasks: list[asyncio.Task] = []
        self.connections = 0

    # -------------------------------------------------- ingestion
    def ingest(self, rec: Any, stream: str | None = None) -> dict | None:
        ev = normalize(rec, stream)
        if ev is None:
            self.state.bad_lines += 1
            return None
        diff = self.state.apply(ev)
        if self.metrics is not None:
            self.metrics.update(self.state)
        self._publish(diff)
        return diff

    def ingest_line(self, line: bytes | str) -> dict | None:
        line = line.strip()
        if not line:
            return None
        try:
            rec = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.state.bad_lines += 1
            self.state.checks.note_drops("?malformed", self.state.bad_lines)
            return None
        return self.ingest(rec)

    def _publish(self, msg: dict) -> None:
        for q in list(self._subs):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:  # a slow subscriber: drop its backlog, resync with a snapshot
                while not q.empty():
                    q.get_nowait()
                q.put_nowait({**self.state.snapshot(), "resync": True})

    async def subscribe(self) -> AsyncIterator[dict]:
        """A snapshot, then every diff. Ends when the collector closes."""
        q: asyncio.Queue = asyncio.Queue(self.sub_queue)
        self._subs.add(q)
        try:
            yield self.state.snapshot()
            while True:
                msg = await q.get()
                if msg is None:
                    return
                yield msg
        finally:
            self._subs.discard(q)

    # -------------------------------------------------- sources
    async def serve(self, host: str = "0.0.0.0", port: int = 0) -> int:
        """Start the TCP listener; returns the bound port."""
        self._server = await asyncio.start_server(self._handle, host, port, limit=LINE_LIMIT)
        return self._server.sockets[0].getsockname()[1]

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        try:
            while True:
                try:
                    line = await reader.readline()
                except (asyncio.LimitOverrunError, ValueError):
                    self.state.bad_lines += 1
                    continue
                if not line:
                    break
                self.ingest_line(line)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def replay(self, run_dir: str | Path, state_dir: str | Path | None = None,
                     speed: float | None = None) -> int:
        """Feed a run directory's events in timestamp order. speed None: as fast as possible;
        else sleep (gap / speed) between events, at most 2 s per gap."""
        events, cfg = load_run(run_dir, state_dir)
        self.state.run_id = self.state.run_id or Path(run_dir).name
        if self.state.attack is None and cfg:
            with contextlib.suppress(Exception):  # an old or partial config: no attacker overlay
                self.state.configure(cfg)
        prev = None
        for i, ev in enumerate(events):
            if speed and prev is not None and ev["ts"] > prev:
                await asyncio.sleep(min((ev["ts"] - prev) / speed, 2.0))
            elif i % 500 == 0:
                await asyncio.sleep(0)
            prev = ev["ts"]
            self.ingest(ev)
        return len(events)

    def poll_status(self, addrs: dict[str, str], hz: float = 2.0) -> asyncio.Task:
        task = asyncio.create_task(self._poll(addrs, hz))
        self._tasks.append(task)
        return task

    async def _poll(self, addrs: dict[str, str], hz: float) -> None:
        import grpc

        from dfl.proto import fl_pb2 as pb
        from dfl.proto import fl_pb2_grpc as rpc

        chans = {n: grpc.aio.insecure_channel(a) for n, a in addrs.items()}
        stubs = {n: rpc.CoordinatorStub(c) for n, c in chans.items()}
        last: dict[str, tuple] = {}
        period = 1.0 / hz

        async def one(name: str) -> None:
            try:
                r = await stubs[name].GetStatus(pb.StatusRequest(), timeout=period * 0.9)
                ev = {"stream": "status", "node": r.node_id or name, "role": r.role, "term": r.term,
                      "leader": r.leader_id, "commit_index": r.commit_index, "open_round": r.open_round_id,
                      "phase": r.round_phase, "model_hash": r.model_hash, "reachable": True, "addr": addrs[name]}
            except grpc.aio.AioRpcError as e:
                ev = {"stream": "status", "node": name, "reachable": False, "error": e.code().name,
                      "addr": addrs[name]}
            key = tuple(ev.get(k) for k in ("role", "term", "leader", "commit_index", "phase", "reachable"))
            if last.get(name) != key:  # only changes become events
                last[name] = key
                self.ingest(ev)

        try:
            while True:
                t0 = time.monotonic()
                await asyncio.gather(*(one(n) for n in stubs))
                await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))
        finally:
            for c in chans.values():
                await c.close()

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 2.0)
        for q in list(self._subs):
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(None)


# ---------------------------------------------------------------- plan / CLI
def status_addrs_from_plan(plan: dict) -> dict[str, str]:
    """Coordinator client addresses: from each coord proc's `deploy.replicas=[...]` /
    `deploy.coordinator=` overrides (keyed by its --node-id), or env DFL_STATUS_ADDR."""
    out: dict[str, str] = {}
    for node in plan.get("nodes", []):
        for p in node.get("procs", []):
            if p.get("role") != "coord":
                continue
            argv = [str(x) for x in p.get("argv", [])]
            if (p.get("env") or {}).get("DFL_STATUS_ADDR"):
                out[p["name"]] = p["env"]["DFL_STATUS_ADDR"]
                continue
            nid = argv[argv.index("--node-id") + 1] if "--node-id" in argv[:-1] else None
            for a in argv:
                key, _, val = a.partition("=")
                try:
                    if key == "deploy.replicas":
                        for r in yaml.safe_load(val) or []:
                            if nid is None or r.get("id") == nid:
                                out[str(r["id"])] = str(r["client"])
                    elif key == "deploy.coordinator":
                        out[nid or p["name"]] = val
                except (yaml.YAMLError, AttributeError, KeyError, TypeError):
                    continue
    return out


def _parse_hostport(s: str) -> tuple[str, int]:
    host, _, port = s.rpartition(":")
    return host or "0.0.0.0", int(port)


def run_config(a, plan: dict | None = None) -> dict | None:
    """The run's config for the live checkers and the attacker overlay: --config with --override
    key=value (the run's own overrides, e.g. the attack a chaos scenario compiled in), else the
    plan's config and overrides, else a replayed run's config.yaml."""
    from dfl.config import load_config

    if a.config:
        return load_config(a.config, list(getattr(a, "override", None) or []))
    meta = (plan or {}).get("meta") or {}
    if meta.get("config"):
        with contextlib.suppress(Exception):  # the plan's config path may not exist on this machine
            return load_config(meta["config"], list(meta.get("overrides") or []))
    if getattr(a, "replay", None) and (Path(a.replay) / "config.yaml").exists():
        return yaml.safe_load((Path(a.replay) / "config.yaml").read_text())
    return None


def _checks_from_args(a, cfg: dict | None) -> LiveChecks:
    limits = Limits.parse(a.limit)
    if cfg:
        ch = LiveChecks.from_config(cfg, skew_ms=a.skew_ms, limits=limits)
    else:
        ch = LiveChecks(skew_ms=a.skew_ms, limits=limits)
    if a.k is not None:
        ch.k = a.k
    if a.replicas is not None:
        ch.replicas = a.replicas
    return ch


async def _amain(a) -> None:
    cfg = None
    plan = json.loads(Path(a.plan).read_text()) if a.plan else None
    cfg = run_config(a, plan)
    state = LiveState(_checks_from_args(a, cfg), clock="wall" if a.listen or (plan and not a.replay) else "event",
                      cfg=cfg)
    a.state = state  # main() reports from it even after Ctrl-C
    metrics = None
    if a.prom:
        from dfl.obs.metrics import Metrics, start_http_server

        metrics = Metrics()
        if start_http_server(a.prom, metrics):
            print(f"prometheus metrics on :{a.prom}", flush=True)
    col = Collector(state, metrics)
    if plan:
        state.run_id = plan.get("run_id")
    listen = a.listen or (f"0.0.0.0:{plan['obs_addr'].rpartition(':')[2]}" if plan and plan.get("obs_addr") else None)
    try:
        if a.replay:
            n = await col.replay(a.replay, a.state_dir, a.speed)
            print(f"replayed {n} events from {a.replay}", flush=True)
        if listen:
            host, port = _parse_hostport(listen)
            port = await col.serve(host, port)
            print(f"collector listening on {host}:{port}", flush=True)
            addrs = status_addrs_from_plan(plan) if plan else {}
            for s in a.status:
                name, _, addr = s.rpartition("=")
                addrs[name or addr] = addr
            if addrs:
                col.poll_status(addrs, a.poll_hz)
            stop = asyncio.Event()
            with contextlib.suppress(NotImplementedError, RuntimeError):
                import signal

                for sig in (signal.SIGINT, signal.SIGTERM):
                    asyncio.get_running_loop().add_signal_handler(sig, stop.set)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), a.duration)
    finally:
        await col.close()


def report(state: LiveState, a) -> int:
    res = state.check_results()
    out = {"run_id": state.run_id, "events": state.cluster()["events"], "drops": dict(state.checks.drops),
           "bad_lines": state.bad_lines, "checks": res}
    print(f"== live checks{f' ({state.run_id})' if state.run_id else ''}: {out['events']} events")
    print(summary_table(res))
    if a.replay and a.compare_post:
        try:
            cmp = compare_with_post(a.replay, res, a.state_dir)
            out["post"] = cmp
            print("== vs dfl.checkers.post")
            for k, v in cmp.items():
                print(f"  {k:<6} live {v['live_status']:<12} post {v['post_status']:<5} {v['agreement']}")
        except Exception as e:
            print(f"  (post-run checkers failed: {type(e).__name__}: {e})")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 1 if any(r["status"] == FAIL for r in res.values()) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--listen", help="host:port for emit() pushes (default: the plan's obs_addr port)")
    ap.add_argument("--plan", help="plan.json: coordinator status addresses, obs_addr, run_id")
    ap.add_argument("--status", action="append", default=[], help="[id=]host:port of a coordinator to poll")
    ap.add_argument("--poll-hz", type=float, default=2.0)
    ap.add_argument("--replay", help="run directory to replay")
    ap.add_argument("--state-dir", help="replay: the run's state dir (default: <run>/state or config's)")
    ap.add_argument("--speed", type=float, default=None, help="replay speed-up (default: as fast as possible)")
    ap.add_argument("--config", help="run config (K, SecAgg, replicas, attack) for live mode")
    ap.add_argument("--override", action="append", default=[], help="key=value applied to --config (repeatable)")
    ap.add_argument("--k", type=int, default=None, help="override K (round.min_participants)")
    ap.add_argument("--replicas", type=int, default=None)
    ap.add_argument("--skew-ms", type=float, default=1.0, help="L-C5 clock-skew tolerance")
    ap.add_argument("--limit", action="append", default=[], help="liveness limit, e.g. leaderless_s=15")
    ap.add_argument("--prom", type=int, default=None, help="serve Prometheus metrics on this port")
    ap.add_argument("--out", help="write checker results as JSON here on exit")
    ap.add_argument("--duration", type=float, default=None, help="live mode: stop after this many seconds")
    ap.add_argument("--compare-post", action="store_true", help="replay: also run dfl.checkers.post")
    a = ap.parse_args(argv)
    if not (a.listen or a.replay or a.plan):
        ap.error("give --listen, --plan or --replay")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    a.state = None
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_amain(a))
    return report(a.state, a) if a.state is not None else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

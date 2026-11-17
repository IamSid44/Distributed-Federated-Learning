"""Live (incremental) versions of the post-run checkers, plus liveness monitors.

    checks = LiveChecks(k=3, replicas=3)
    for ev in events:            # normalized events, see dfl.obs.collector
        checks.observe(ev)
    checks.results(now)          # {name: {status, detail, evidence, violations, value}}

Each event is processed in O(1) amortized time, so the collector can re-evaluate every check
after every event. A check is `pass`, `fail`, `inconclusive` or `n/a` (not applicable, as in
dfl.checkers.post). A violation, once seen, is a fail for good. A pass turns inconclusive when
the events it needs are missing, or when a node that emits those events reported dropped
records (an `obs` event with `dropped` > 0; emitters drop under backpressure, see emit.py).

  L-C1  at most one leader per term                 raft role changes, coord became_leader, GetStatus
  L-C2  at most one ACCEPTED per (round, client)    audit
  L-C4  replicas agree: same entry at each index, same committed model hash per round   applied
  L-C5  no accept after deadline + skew, none with a stale fence term   audit vs applied deadlines
  L-C6  every commit has >= K contributing inputs   applied (inputs / accepts) or metrics rows
  L-C7  no client reveals both share types for one peer in a round      client reveal events
  L-C9  unmask request's applied_index >= the survivor set's log index  coord vs applied
  L-leaderless  longest leaderless interval (startup excluded) <= limit
  L-commit-gap  longest time without a commit <= limit
  L-abort-rate  aborted / closed rounds <= limit
  L-recovery    after each chaos fault ends, the next commit comes within the limit

Event fields used (all events carry ts, node, stream):
  raft     role, term, leader                 status   role, term, leader, reachable
  coord    event (became_leader | lost_leadership | failpoint | round_committed | finished |
           unmask_request_sent), term, round_id, group, applied_index, point
  audit    t (acceptance time, s), round_id, client_id, status, term, fence_term
  applied  index, kind, round, ok, model_hash, deadline (ms), phase, [group], [inputs], [secagg]
  metrics  round_id, outcome (commit | abort), contributing, accepted
  client   kind (reveal | reveal_refused), client_id, round_id, b, s
  chaos    action, target, [fault_id], [phase start|end], [for_s | for | duration_s]
  proc     proc | name, event | kind (start | exit | killed | ...)
  obs      dropped (cumulative count of records this node's emitter dropped)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PASS, FAIL, INCONCLUSIVE, NA = "pass", "fail", "inconclusive", "n/a"
EVIDENCE_MAX = 10

# chaos actions that inject a fault vs. clear one; instantaneous faults end when they start
END_ACTIONS = {"heal", "clear", "clear_rule", "resume", "restart", "end", "stop"}
END_PHASES = {"end", "ended", "stop", "stopped", "heal", "healed", "clear", "cleared", "off"}
INSTANT_ACTIONS = {"kill", "failpoint", "crash", "rst"}
DOWN_ACTIONS = {"kill", "pause", "crash"}
PROC_DOWN = {"exit", "exited", "killed", "kill", "crash", "crashed", "died", "dead", "stopped", "paused", "pause"}
PROC_UP = {"start", "started", "spawn", "spawned", "restart", "restarted", "resume", "resumed", "running"}


@dataclass
class Limits:
    leaderless_s: float = 30.0
    commit_gap_s: float = 300.0
    abort_rate: float = 0.5
    recovery_s: float = 120.0

    @classmethod
    def parse(cls, items: list[str] | None) -> Limits:
        """From CLI strings like ["leaderless_s=15", "abort_rate=0.3"]."""
        lim = cls()
        for it in items or []:
            key, _, val = it.partition("=")
            if not hasattr(lim, key):
                raise ValueError(f"unknown limit {key!r}; known: {list(asdict(lim))}")
            setattr(lim, key, float(val))
        return lim


def _int(x: Any) -> int | None:
    try:
        return None if x is None else int(x)
    except (TypeError, ValueError):
        return None


def contributing_inputs(r) -> int:
    """Inputs a committed round aggregated: |accepted| (plain), or the survivors of every group
    that met its threshold (SecAgg). Same rule as dfl.checkers.post.c6."""
    if not r.secagg:
        return len(r.accepted)
    return sum(len(g["survivors"]) for g in r.groups.values()
               if len(g["survivors"] or []) >= g["threshold"])


# ---------------------------------------------------------------- liveness tracking
@dataclass
class Fault:
    id: str
    kind: str
    target: str
    start: float
    end: float | None = None           # None: still active until a heal/end event
    recovered_at: float | None = None
    source: str = "chaos"

    def active(self, now: float) -> bool:
        return self.start <= now and (self.end is None or now < self.end)

    @property
    def recovery_s(self) -> float | None:
        return None if self.recovered_at is None or self.end is None else self.recovered_at - self.end


class Liveness:
    """Who leads, when rounds close, which faults are active. Shared by the liveness monitors
    and by the collector's LiveState (so leader tracking exists exactly once)."""

    def __init__(self) -> None:
        self.first_ts: float | None = None
        self.last_ts: float | None = None
        self.leader: tuple[str, int] | None = None   # (node, term)
        self.leader_since: float | None = None
        self.leaderless_since: float | None = None
        self.leaderless_cause = "startup"
        self.intervals: list[dict] = []              # closed leaderless intervals
        self.first_leader_ts: float | None = None
        self.elections = 0                            # distinct (term, node) leaderships observed
        self.max_term = 0
        self.commits: dict[int, float] = {}
        self.aborts: dict[int, float] = {}
        self.last_commit_ts: float | None = None
        self.max_gap = 0.0
        self.finished_ts: float | None = None
        self.faults: dict[str, Fault] = {}
        self._fault_seq = 0

    # -------------------------------------------------- leader
    def _on_leader(self, node: str, term: int, ts: float) -> None:
        self.max_term = max(self.max_term, term)
        if self.leader == (node, term):
            return
        if self.leader is not None and term < self.leader[1]:
            return  # an old leadership reported late
        if self.leaderless_since is not None:
            self.intervals.append({"start": self.leaderless_since, "end": ts, "s": ts - self.leaderless_since,
                                   "cause": self.leaderless_cause})
        self.leader, self.leader_since, self.leaderless_since = (node, term), ts, None
        self.first_leader_ts = self.first_leader_ts if self.first_leader_ts is not None else ts
        self.elections += 1

    def _on_gone(self, node: str | None, ts: float, cause: str, term: int | None = None) -> None:
        if self.leader is None or self.finished_ts is not None:
            return
        if node is not None and not _same_node(node, self.leader[0]):
            return
        if term is not None and term < self.leader[1]:
            return
        self.leader, self.leaderless_since, self.leaderless_cause = None, ts, cause

    def _on_term(self, term: int, ts: float) -> None:
        """A replica moved to a term above the leader's: that leadership is over."""
        self.max_term = max(self.max_term, term)
        if self.leader is not None and term > self.leader[1]:
            self._on_gone(None, ts, f"term {term} started")

    # -------------------------------------------------- rounds
    def _close(self, rid: int | None, outcome: str, ts: float) -> None:
        if rid is None or rid in self.commits or rid in self.aborts:
            return
        if outcome == "abort":
            self.aborts[rid] = ts
            return
        self.commits[rid] = ts
        if self.last_commit_ts is None or ts > self.last_commit_ts:
            origin = self.last_commit_ts if self.last_commit_ts is not None else self._gap_origin()
            if origin is not None:
                self.max_gap = max(self.max_gap, ts - origin)
            self.last_commit_ts = ts
        for f in self.faults.values():
            if f.recovered_at is None and f.end is not None and f.end <= ts:
                f.recovered_at = ts

    def _gap_origin(self) -> float | None:
        return self.first_leader_ts if self.first_leader_ts is not None else self.first_ts

    def current_gap(self, now: float) -> float | None:
        origin = self.last_commit_ts if self.last_commit_ts is not None else self._gap_origin()
        if origin is None:
            return None
        end = self.finished_ts if self.finished_ts is not None else now
        return max(0.0, end - origin)

    # -------------------------------------------------- faults
    def _fault_start(self, kind: str, target: str, ts: float, fid: str | None, dur: float | None,
                     source: str = "chaos") -> None:
        if fid is None:
            self._fault_seq += 1
            fid = f"{kind}:{target}:{self._fault_seq}"
        if fid in self.faults:
            return
        end = ts if kind in INSTANT_ACTIONS and dur is None else (ts + dur if dur is not None else None)
        self.faults[fid] = Fault(fid, kind, target, ts, end, source=source)

    def _fault_end(self, action: str, target: str, ts: float, fid: str | None) -> None:
        for f in self.faults.values():
            if f.end is not None and f.end <= ts:
                continue
            if fid is not None:
                hit = f.id == fid
            elif action == "resume":
                hit = f.kind == "pause" and (not target or f.target == target)
            elif action == "restart":
                hit = f.kind in ("kill", "pause", "crash") and (not target or f.target == target)
            else:  # heal / clear / end: everything matching the target, or everything
                hit = not target or f.target == target or target in f.target
            if hit:
                f.end = ts if f.end is None else min(f.end, ts)

    def active_faults(self, now: float) -> list[Fault]:
        return [f for f in self.faults.values() if f.active(now)]

    # -------------------------------------------------- events
    def observe(self, ev: dict) -> None:
        ts = float(ev.get("ts") or 0.0)
        self.first_ts = ts if self.first_ts is None else min(self.first_ts, ts)
        self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)
        if self.leaderless_since is None and self.leader is None:
            self.leaderless_since = ts  # startup: no leader yet
        s, node = ev.get("stream"), str(ev.get("node", "?"))
        term = _int(ev.get("term"))
        if s in ("raft", "status"):
            if s == "status" and ev.get("reachable") is False:
                self._on_gone(node, ts, "unreachable")
                return
            role = ev.get("role")
            if role == "leader" and term is not None:
                self._on_leader(node, term, ts)
            elif role:
                if term is not None:
                    self._on_term(term, ts)
                self._on_gone(node, ts, f"{node} became {role}", term)
        elif s == "coord":
            e = ev.get("event")
            if e == "became_leader" and term is not None:
                self._on_leader(node, term, ts)
            elif e == "lost_leadership":
                self._on_gone(node, ts, f"{node} lost leadership")
            elif e == "failpoint":
                self._on_gone(node, ts, f"failpoint {ev.get('point')} on {node}")
                self._fault_start("failpoint", node, ts, f"failpoint:{ev.get('round_id')}:{ev.get('point')}",
                                  None, source="coord")
            elif e == "round_committed":
                self._close(_int(ev.get("round_id")), "commit", ts)
            elif e == "finished":
                self.finished_ts = ts if self.finished_ts is None else min(self.finished_ts, ts)
        elif s == "applied" and ev.get("ok", True):
            if ev.get("kind") == "committed":
                self._close(_int(ev.get("round")), "commit", ts)
            elif ev.get("kind") == "aborted":
                self._close(_int(ev.get("round")), "abort", ts)
        elif s == "metrics" and ev.get("outcome") in ("commit", "abort"):
            self._close(_int(ev.get("round_id")), ev["outcome"], ts)
        elif s == "chaos":
            self._chaos(ev, ts)
        elif s == "proc":
            what = str(ev.get("event") or ev.get("kind") or ev.get("action") or "").lower()
            name = str(ev.get("proc") or ev.get("name") or ev.get("target") or "")
            if what in PROC_DOWN and name:
                self._on_gone(name, ts, f"{name} {what}")

    def _chaos(self, ev: dict, ts: float) -> None:
        action = str(ev.get("action") or ev.get("kind") or "fault").lower()
        phase = str(ev.get("phase") or ev.get("state") or "").lower()
        target = _target(ev.get("target") or ev.get("node_target") or ev.get("dst") or "")
        if target == "leader" and self.leader is not None:
            target = self.leader[0]
        fid = ev.get("fault_id") or ev.get("id")
        fid = str(fid) if fid is not None else None
        if action in END_ACTIONS or phase in END_PHASES:
            self._fault_end(action, target, ts, fid)
            return
        dur = next((float(ev[k]) for k in ("for_s", "for", "duration_s") if ev.get(k) is not None), None)
        self._fault_start(action, target, ts, fid, dur)
        if action in DOWN_ACTIONS and target:
            self._on_gone(target, ts, f"chaos {action} {target}")


def _target(t: Any) -> str:
    t = str(t)
    for p in ("proc:", "node:"):
        if t.startswith(p):
            return t[len(p):]
    return t


def _same_node(a: str, b: str) -> bool:
    """`coord_r0` (a process name) and `r0` (a replica id) name the same coordinator."""
    return a == b or a.endswith(f"_{b}") or b.endswith(f"_{a}")


# ---------------------------------------------------------------- checks
class Check:
    name = ""
    title = ""
    streams: tuple[str, ...] = ()

    def __init__(self, ctx: LiveChecks):
        self.ctx = ctx

    def observe(self, ev: dict) -> None: ...

    def verdict(self, now: float) -> tuple[str, str, list, int, float | None]:
        """(status, detail, evidence, violations, value) before the drop rule is applied."""
        raise NotImplementedError


class C1(Check):
    name, title, streams = "L-C1", "at most one leader per term", ("raft", "coord", "status")

    def __init__(self, ctx):
        super().__init__(ctx)
        self.leaders: dict[int, set[str]] = defaultdict(set)
        self.bad: dict[int, list[str]] = {}

    def observe(self, ev):
        s, term = ev.get("stream"), _int(ev.get("term"))
        lead = (s in ("raft", "status") and ev.get("role") == "leader") or \
            (s == "coord" and ev.get("event") == "became_leader")
        if not lead or term is None:
            return
        node = str(ev.get("node"))
        self.leaders[term].add(node)
        if len(self.leaders[term]) > 1:
            self.bad[term] = sorted(self.leaders[term])

    def verdict(self, now):
        if self.bad:
            ev = [{"term": t, "leaders": n} for t, n in sorted(self.bad.items())]
            return FAIL, f"terms with two leaders: {dict(sorted(self.bad.items()))}", ev, len(self.bad), None
        if not self.leaders:
            return INCONCLUSIVE, "no leader observed yet", [], 0, None
        return PASS, f"{len(self.leaders)} terms, one leader each", [], 0, float(len(self.leaders))


class C2(Check):
    name, title, streams = "L-C2", "an update is accepted at most once per (round, client)", ("audit",)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.count: dict[tuple, int] = defaultdict(int)
        self.audits = 0
        self.dups: list[dict] = []

    def observe(self, ev):
        if ev.get("stream") != "audit":
            return
        self.audits += 1
        if ev.get("status") != "ACCEPTED":
            return
        key = (_int(ev.get("round_id")), str(ev.get("client_id")))
        self.count[key] += 1
        if self.count[key] == 2:
            self.dups.append({"round_id": key[0], "client_id": key[1], "ts": ev.get("ts"), "node": ev.get("node")})

    def verdict(self, now):
        if self.dups:
            return FAIL, f"accepted twice: {[(d['round_id'], d['client_id']) for d in self.dups[:5]]}", \
                self.dups[:EVIDENCE_MAX], len(self.dups), None
        if not self.audits:
            return INCONCLUSIVE, "no submission audit events", [], 0, None
        return PASS, f"{len(self.count)} accepted updates, each once", [], 0, float(len(self.count))


class C4(Check):
    name, title, streams = "L-C4", "replicas apply the same entries and commit the same model hashes", ("applied",)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.at: dict[int, tuple[str, tuple]] = {}           # index -> (first node, entry signature)
        self.round_hash: dict[int, dict[str, str]] = defaultdict(dict)
        self.nodes: set[str] = set()
        self.bad_index: list[dict] = []
        self.bad_round: dict[int, dict[str, str]] = {}

    def observe(self, ev):
        if ev.get("stream") != "applied":
            return
        node, idx = str(ev.get("node")), _int(ev.get("index"))
        self.nodes.add(node)
        if idx is None:
            return
        sig = (ev.get("kind"), _int(ev.get("round")), bool(ev.get("ok", True)), ev.get("model_hash"))
        first = self.at.setdefault(idx, (node, sig))
        if first[1] != sig and first[0] != node and len(self.bad_index) < 1000:
            self.bad_index.append({"index": idx, first[0]: list(first[1]), node: list(sig)})
        rid = _int(ev.get("round"))
        if ev.get("kind") == "committed" and ev.get("ok", True) and rid is not None:
            per = self.round_hash[rid]
            per[node] = str(ev.get("model_hash"))
            if len(set(per.values())) > 1:
                self.bad_round[rid] = dict(per)

    def verdict(self, now):
        if self.bad_index or self.bad_round:
            ev = [{"round": r, "hashes": h} for r, h in sorted(self.bad_round.items())] + self.bad_index
            return FAIL, f"replicas disagree: rounds {sorted(self.bad_round)}, " \
                         f"{len(self.bad_index)} log indices", ev[:EVIDENCE_MAX], \
                len(self.bad_round) + len(self.bad_index), None
        reps = self.ctx.replicas
        if len(self.nodes) < 2:
            if reps == 1:
                return NA, "single replica", [], 0, None
            have = f"{len(self.nodes)} of {reps}" if reps else str(len(self.nodes))
            return INCONCLUSIVE, f"applied events from {have} replicas", [], 0, None
        compared = sum(1 for h in self.round_hash.values() if len(h) >= 2)
        if self.round_hash and not compared:
            return INCONCLUSIVE, "no committed round seen on two replicas yet", [], 0, None
        return PASS, f"{len(self.nodes)} replicas agree on {len(self.at)} entries and " \
                     f"{len(self.round_hash)} committed model hashes ({compared} cross-checked)", [], 0, \
            float(compared)


class C5(Check):
    name, title, streams = "L-C5", "no update accepted late or with a stale fence term", ("audit", "applied")

    def __init__(self, ctx):
        super().__init__(ctx)
        self.deadline: dict[int, int] = {}
        self.accepts: dict[int, list[tuple[float, str]]] = defaultdict(list)  # round -> [(t_ms, client)]
        self.late: dict[int, list[dict]] = {}
        self.stale: list[dict] = []
        self.unknown = 0
        self.n_accepts = 0
        self.rejected = 0

    def _eval_round(self, rid: int) -> None:
        dl = self.deadline[rid] + self.ctx.skew_ms
        bad = [{"round_id": rid, "client_id": c, "t_ms": t, "deadline_ms": self.deadline[rid]}
               for t, c in self.accepts[rid] if t > dl]
        if bad:
            self.late[rid] = bad
        else:
            self.late.pop(rid, None)

    def observe(self, ev):
        s = ev.get("stream")
        if s == "applied":
            rid, dl = _int(ev.get("round")), _int(ev.get("deadline"))
            if rid is None or dl is None or dl <= 0:
                return
            old = self.deadline.get(rid)
            if old is None or dl > old:
                if old is None:
                    self.unknown -= len(self.accepts.get(rid, ()))
                self.deadline[rid] = dl
                if self.accepts.get(rid):
                    self._eval_round(rid)
            return
        if s != "audit":
            return
        if ev.get("status") in ("REJECTED_LATE", "REJECTED_STALE_TERM"):
            self.rejected += 1
        if ev.get("status") != "ACCEPTED":
            return
        self.n_accepts += 1
        rid, cid = _int(ev.get("round_id")), str(ev.get("client_id"))
        ft, t = _int(ev.get("fence_term")), _int(ev.get("term"))
        if ft is not None and t is not None and ft < t:
            self.stale.append({"round_id": rid, "client_id": cid, "fence_term": ft, "term": t})
        t_s = ev.get("t", ev.get("ts"))
        if rid is None or t_s is None:
            return
        self.accepts[rid].append((float(t_s) * 1000.0, cid))
        if rid in self.deadline:
            if float(t_s) * 1000.0 > self.deadline[rid] + self.ctx.skew_ms:
                self._eval_round(rid)
        else:
            self.unknown += 1

    def verdict(self, now):
        late = [x for v in self.late.values() for x in v]
        if late or self.stale:
            ev = [{**x, "why": "after deadline"} for x in late] + [{**x, "why": "stale term"} for x in self.stale]
            return FAIL, f"accepted late or stale: {[(x['round_id'], x['client_id'], x['why']) for x in ev[:5]]}", \
                ev[:EVIDENCE_MAX], len(ev), None
        if not self.n_accepts:
            return INCONCLUSIVE, "no accepted updates observed", [], 0, None
        if self.unknown:
            return INCONCLUSIVE, f"{self.unknown} accepted updates in rounds with no known deadline", [], 0, None
        return PASS, f"0 late/stale accepted (skew {self.ctx.skew_ms:g} ms); {self.rejected} correctly rejected", \
            [], 0, float(self.rejected)


class C6(Check):
    name, title, streams = "L-C6", "a round commits only with >= K contributing inputs", ("applied", "metrics", "coord")

    # source priority for a round's input count: explicit (replay) > metrics.contributing >
    # metrics.accepted (plain round) > counted accept entries (plain round)
    def __init__(self, ctx):
        super().__init__(ctx)
        self.committed: set[int] = set()
        self.inputs: dict[int, tuple[int, int]] = {}  # round -> (priority, n)
        self.accept_idx: dict[int, set[int]] = defaultdict(set)
        self.metrics_accepted: dict[int, int] = {}
        self.bad: dict[int, int] = {}

    def _set(self, rid: int, prio: int, n: int | None) -> None:
        if n is None:
            return
        if rid in self.inputs and self.inputs[rid][0] > prio:
            return
        self.inputs[rid] = (prio, n)
        self._eval(rid)

    def _eval(self, rid: int) -> None:
        k = self.ctx.k
        if k is None or rid not in self.committed or rid not in self.inputs:
            return
        n = self.inputs[rid][1]
        if n < k:
            self.bad[rid] = n
        else:
            self.bad.pop(rid, None)

    def _commit(self, rid: int) -> None:
        if rid in self.committed:
            return
        self.committed.add(rid)
        if self.ctx.round_secagg.get(rid) is False:
            if rid in self.metrics_accepted:
                self._set(rid, 1, self.metrics_accepted[rid])
            elif self.accept_idx.get(rid):
                self._set(rid, 0, len(self.accept_idx[rid]))
        self._eval(rid)

    def observe(self, ev):
        s = ev.get("stream")
        if s == "applied" and ev.get("ok", True):
            rid, kind = _int(ev.get("round")), ev.get("kind")
            if rid is None:
                return
            if kind == "accept" and _int(ev.get("index")) is not None:
                self.accept_idx[rid].add(int(ev["index"]))
            elif kind == "committed":
                if ev.get("inputs") is not None:
                    self._set(rid, 3, _int(ev["inputs"]))
                self._commit(rid)
        elif s == "metrics" and ev.get("outcome") == "commit":
            rid = _int(ev.get("round_id"))
            if rid is None:
                return
            if ev.get("contributing") is not None:
                self._set(rid, 2, _int(ev["contributing"]))
            elif ev.get("accepted") is not None:
                self.metrics_accepted[rid] = int(ev["accepted"])
                if self.ctx.round_secagg.get(rid) is False or \
                        (rid not in self.ctx.round_secagg and self.ctx.secagg is False):
                    self._set(rid, 1, int(ev["accepted"]))
            self._commit(rid)
        elif s == "coord" and ev.get("event") == "round_committed":
            rid = _int(ev.get("round_id"))
            if rid is not None:
                self._commit(rid)

    def verdict(self, now):
        k = self.ctx.k
        if self.bad:
            ev = [{"round_id": r, "inputs": n, "k": k} for r, n in sorted(self.bad.items())]
            return FAIL, f"committed below K={k}: {sorted(self.bad.items())[:5]}", ev[:EVIDENCE_MAX], \
                len(self.bad), None
        if k is None:
            return INCONCLUSIVE, "K unknown (give --config or --k)", [], 0, None
        if not self.committed:
            return INCONCLUSIVE, "no committed round observed", [], 0, None
        unknown = sorted(self.committed - set(self.inputs))
        if unknown:
            return INCONCLUSIVE, f"input count unknown for rounds {unknown[:10]}", [], 0, None
        return PASS, f"all {len(self.committed)} commits had >= K={k} inputs", [], 0, \
            float(min(n for _, n in self.inputs.values()))


class C7(Check):
    name, title, streams = "L-C7", "no client reveals both share types for one peer", ("client",)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.revealed: dict[tuple, dict[str, str]] = defaultdict(dict)
        self.bad: list[dict] = []
        self.reveals = 0
        self.refused = 0
        self.client_events = 0

    def observe(self, ev):
        if ev.get("stream") != "client":
            return
        self.client_events += 1
        kind = ev.get("kind")
        if kind == "reveal_refused":
            self.refused += 1
        if kind != "reveal":
            return
        self.reveals += 1
        key = (str(ev.get("client_id") or ev.get("node")), _int(ev.get("round_id")))
        for share, peers in (("b", ev.get("b") or []), ("s", ev.get("s") or [])):
            for p in peers:
                prev = self.revealed[key].setdefault(str(p), share)
                if prev != share:
                    self.bad.append({"client_id": key[0], "round_id": key[1], "peer": str(p)})

    def verdict(self, now):
        if self.bad:
            seen = [(b["client_id"], b["round_id"], b["peer"]) for b in self.bad[:5]]
            return FAIL, f"both share types revealed: {seen}", self.bad[:EVIDENCE_MAX], len(self.bad), None
        secagg = any(self.ctx.round_secagg.values()) or (not self.ctx.round_secagg and self.ctx.secagg)
        if not secagg and not self.reveals:
            return NA, "no SecAgg rounds", [], 0, None
        if not self.client_events:
            return INCONCLUSIVE, "SecAgg rounds but no client events", [], 0, None
        n = sum(len(x) for x in self.revealed.values())
        return PASS, f"{n} reveals, never both types; {self.refused} refusals", [], 0, float(self.refused)


class C9(Check):
    name, title, streams = "L-C9", "unmasking only after the survivor sets are committed", ("coord", "applied")

    def __init__(self, ctx):
        super().__init__(ctx)
        self.surv: dict[tuple[int, int], int] = {}     # (round, group) -> log index
        self.surv_all: dict[int, int] = {}             # round -> index at which every group's set was in
        self.grouped: set[int] = set()                 # rounds whose survivor events carry the group
        self.pending: dict[int, list[dict]] = defaultdict(list)
        self.requests = 0
        self.bad: list[dict] = []

    def _need(self, rid: int, gid: int | None) -> int | None:
        if gid is not None and (rid, gid) in self.surv:
            return self.surv[(rid, gid)]
        if rid in self.grouped and gid is not None:
            return None
        return self.surv_all.get(rid)  # stricter than per group: all groups' sets committed

    def _eval(self, req: dict) -> bool:
        need = self._need(req["round_id"], req["group"])
        if need is None:
            return False
        if req["applied_index"] is None or req["applied_index"] < need:
            self.bad.append({**req, "survivors_index": need})
        return True

    def observe(self, ev):
        s = ev.get("stream")
        if s == "applied" and ev.get("kind") == "survivors" and ev.get("ok", True):
            rid, idx, gid = _int(ev.get("round")), _int(ev.get("index")), _int(ev.get("group"))
            if rid is None or idx is None:
                return
            if gid is not None:
                self.grouped.add(rid)
                self.surv.setdefault((rid, gid), idx)
            if ev.get("phase") == "survivors_committed":
                self.surv_all.setdefault(rid, idx)
            if self.pending.get(rid):
                self.pending[rid] = [r for r in self.pending[rid] if not self._eval(r)]
        elif s == "coord" and ev.get("event") == "unmask_request_sent":
            self.requests += 1
            req = {"round_id": _int(ev.get("round_id")), "group": _int(ev.get("group")),
                   "applied_index": _int(ev.get("applied_index")), "node": ev.get("node")}
            if req["round_id"] is None:
                return
            if not self._eval(req):
                self.pending[req["round_id"]].append(req)

    def verdict(self, now):
        if self.bad:
            seen = [(b["round_id"], b["group"], b["applied_index"], b["survivors_index"]) for b in self.bad[:5]]
            return FAIL, f"unmask before survivors committed: {seen}", self.bad[:EVIDENCE_MAX], len(self.bad), None
        if not self.requests:
            return NA, "no unmask requests", [], 0, None
        pend = sum(len(v) for v in self.pending.values())
        if pend:
            return INCONCLUSIVE, f"{pend} unmask requests whose survivor-set index is unknown", [], 0, None
        return PASS, f"{self.requests} unmask requests, all after their survivor sets committed", [], 0, \
            float(self.requests)


# ---------------------------------------------------------------- liveness monitors
class Leaderless(Check):
    name, title = "L-leaderless", "leaderless intervals stay short"
    streams = ("raft", "coord", "status", "chaos", "proc")

    def verdict(self, now):
        lv, lim = self.ctx.live, self.ctx.limits.leaderless_s
        ivs = list(lv.intervals)
        if lv.leaderless_since is not None and lv.finished_ts is None:
            ivs.append({"start": lv.leaderless_since, "end": None, "s": max(0.0, now - lv.leaderless_since),
                        "cause": lv.leaderless_cause})
        if lv.first_leader_ts is None:
            cur = ivs[-1]["s"] if ivs else 0.0
            if cur > lim:
                return FAIL, f"no leader for {cur:.1f} s since the first event (limit {lim:g} s)", ivs, 1, cur
            return INCONCLUSIVE, "no leader observed yet", ivs, 0, cur
        failures = [iv for iv in ivs if iv["cause"] != "startup"]
        worst = max((iv["s"] for iv in failures), default=0.0)
        over = [iv for iv in failures if iv["s"] > lim]
        cur = ivs[-1]["s"] if ivs and ivs[-1]["end"] is None else 0.0
        detail = f"{len(failures)} leaderless intervals after startup, longest {worst:.2f} s (limit {lim:g} s)"
        if cur:
            detail += f"; leaderless for {cur:.1f} s now"
        return (FAIL if over else PASS), detail, ivs[-EVIDENCE_MAX:], len(over), worst


class CommitGap(Check):
    name, title, streams = "L-commit-gap", "rounds keep committing", ("applied", "coord", "metrics")

    def verdict(self, now):
        lv, lim = self.ctx.live, self.ctx.limits.commit_gap_s
        cur = lv.current_gap(now)
        if cur is None:
            return INCONCLUSIVE, "no events", [], 0, None
        worst = max(lv.max_gap, cur)
        ev = [{"last_commit_ts": lv.last_commit_ts, "since_last_commit_s": cur, "max_gap_s": worst,
               "commits": len(lv.commits)}]
        if worst > lim:
            return FAIL, f"{worst:.1f} s without a commit (limit {lim:g} s)", ev, 1, cur
        if not lv.commits:
            return INCONCLUSIVE, f"no commit yet ({cur:.1f} s)", ev, 0, cur
        done = " (run finished)" if lv.finished_ts is not None else ""
        return PASS, f"{len(lv.commits)} commits; longest gap {worst:.1f} s, last {cur:.1f} s ago{done}", ev, 0, cur


class AbortRate(Check):
    name, title, streams = "L-abort-rate", "few rounds abort", ("applied", "metrics")

    def verdict(self, now):
        lv, lim = self.ctx.live, self.ctx.limits.abort_rate
        closed = len(lv.commits) + len(lv.aborts)
        if not closed:
            return INCONCLUSIVE, "no closed rounds", [], 0, None
        rate = len(lv.aborts) / closed
        ev = [{"aborted": sorted(lv.aborts), "committed": len(lv.commits)}]
        detail = f"{len(lv.aborts)}/{closed} rounds aborted ({rate:.0%}, limit {lim:.0%})"
        return (FAIL if rate > lim else PASS), detail, ev, int(rate > lim), rate


class Recovery(Check):
    name, title, streams = "L-recovery", "a commit follows every fault within the limit", ("chaos", "coord", "applied")

    def verdict(self, now):
        lv, lim = self.ctx.live, self.ctx.limits.recovery_s
        if not lv.faults:
            return NA, "no faults injected", [], 0, None
        rows, over, pending = [], 0, 0
        for f in lv.faults.values():
            row = {**asdict(f), "recovery_s": f.recovery_s, "active": f.active(now)}
            rows.append(row)
            if f.end is None or f.end > now:
                continue  # still active: recovery is measured from its end
            if f.recovered_at is not None:
                over += f.recovery_s > lim
            elif lv.finished_ts is not None:
                row["note"] = "run finished before another commit was needed"
            else:
                waiting = now - f.end
                row["waiting_s"] = waiting
                if waiting > lim:
                    over += 1
                else:
                    pending += 1
        done = [r["recovery_s"] for r in rows if r["recovery_s"] is not None]
        worst = max(done, default=None)
        detail = f"{len(rows)} faults, {len(done)} recovered" + \
            (f", slowest {worst:.2f} s" if worst is not None else "") + f" (limit {lim:g} s)"
        if over:
            return FAIL, detail, rows[-EVIDENCE_MAX:], over, worst
        if pending or any(r["active"] for r in rows):
            return INCONCLUSIVE, detail + f"; {pending} recovering, " \
                f"{sum(r['active'] for r in rows)} active", rows[-EVIDENCE_MAX:], 0, worst
        return PASS, detail, rows[-EVIDENCE_MAX:], 0, worst


SAFETY = (C1, C2, C4, C5, C6, C7, C9)
LIVENESS = (Leaderless, CommitGap, AbortRate, Recovery)
POST_NAME = {"L-C1": "C1", "L-C2": "C2", "L-C4": "C4", "L-C5": "C5", "L-C6": "C6", "L-C7": "C7", "L-C9": "C9"}


@dataclass
class LiveChecks:
    k: int | None = None              # round.min_participants
    secagg: bool | None = None        # secagg.enabled, a fallback when no round opens were seen
    replicas: int | None = None       # coordinator replicas (1: single node)
    skew_ms: float = 1.0
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self) -> None:
        self.live = Liveness()
        self.round_secagg: dict[int, bool] = {}
        self.drops: dict[str, int] = {}
        self.node_streams: dict[str, set[str]] = defaultdict(set)
        self.events = 0
        self.checks: dict[str, Check] = {c.name: c(self) for c in (*SAFETY, *LIVENESS)}

    @classmethod
    def from_config(cls, cfg: dict, **kw) -> LiveChecks:
        reps = (cfg.get("deploy") or {}).get("replicas") or []
        return cls(k=int(cfg["round"]["min_participants"]), secagg=bool((cfg.get("secagg") or {}).get("enabled")),
                   replicas=len(reps) or 1, **kw)

    def note_drops(self, node: str, dropped: int) -> None:
        self.drops[node] = max(self.drops.get(node, 0), int(dropped))

    def observe(self, ev: dict) -> None:
        self.events += 1
        s, node = ev.get("stream"), str(ev.get("node", "?"))
        self.node_streams[node].add(str(s))
        if s == "obs" and ev.get("dropped") is not None:
            self.note_drops(node, ev["dropped"])
        if s == "applied" and ev.get("kind") == "open" and ev.get("ok", True) and _int(ev.get("round")) is not None:
            sa = ev.get("secagg")
            self.round_secagg[int(ev["round"])] = bool(sa) if sa is not None else ev.get("phase") == "keys"
        self.live.observe(ev)
        for c in self.checks.values():
            c.observe(ev)

    def _drops_for(self, streams: tuple[str, ...]) -> dict[str, int]:
        """Drops at nodes that emit these streams, or at nodes whose streams are unknown."""
        out = {}
        for n, d in self.drops.items():
            seen = self.node_streams.get(n, set()) - {"obs"}
            if d > 0 and (not seen or seen & set(streams)):
                out[n] = d
        return out

    def results(self, now: float | None = None) -> dict[str, dict]:
        now = now if now is not None else (self.live.last_ts or 0.0)
        out = {}
        for name, c in self.checks.items():
            try:
                status, detail, evidence, violations, value = c.verdict(now)
            except Exception as e:  # a checker crash is a failure to verify, not a violation
                status, detail, evidence, violations, value = INCONCLUSIVE, f"checker error: {e!r}", [], 0, None
            drops = self._drops_for(c.streams)
            if drops and status == PASS:
                status = INCONCLUSIVE
                detail += f"; but {sum(drops.values())} events were dropped by {sorted(drops)}"
            if value is not None and not math.isfinite(value):
                value = None
            out[name] = {"name": name, "title": c.title, "status": status, "detail": detail,
                         "evidence": evidence, "violations": int(violations), "value": value}
        return out


def summary_table(results: dict[str, dict]) -> str:
    return "\n".join(f"  {r['name']:<13} {r['status']:<12} {r['detail']}" for r in results.values())


def compare_with_post(run_dir: str | Path, results: dict[str, dict], state_dir: str | Path | None = None) -> dict:
    """Run dfl.checkers.post on the same run and pair its verdicts with ours.
    agreement: same | live-inconclusive (we could not decide) | DISAGREE."""
    from dfl.checkers import post

    v = post.RunView(Path(run_dir))
    if state_dir is not None and Path(state_dir) != v.state_dir:  # merged multi-node layouts
        v = _post_view_with_state(post, Path(run_dir), Path(state_dir))
    theirs = post.check_run(v)
    to_live = {post.PASS: PASS, post.FAIL: FAIL, post.NA: NA}
    out = {}
    for live_name, post_name in POST_NAME.items():
        p_status, p_detail = theirs[post_name]
        mine = results[live_name]["status"]
        p = to_live.get(p_status, p_status)
        agree = "same" if p == mine else ("live-inconclusive" if mine == INCONCLUSIVE else "DISAGREE")
        out[live_name] = {"post": post_name, "post_status": p, "post_detail": p_detail, "live_status": mine,
                          "agreement": agree}
    return out


def _post_view_with_state(post, run_dir: Path, state_dir: Path):
    import inspect

    if "state_dir" not in inspect.signature(post.RunView).parameters:
        raise RuntimeError(f"dfl.checkers.post.RunView takes no state_dir; cannot point it at {state_dir}")
    return post.RunView(run_dir, state_dir=state_dir)

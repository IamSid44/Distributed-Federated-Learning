"""SWIM membership (Das, Gupta and Motivala 2002) as a pure state machine.

Like dfl/raft/core.py there are no sockets, threads or clocks here. The caller feeds it

    tick(now_ms)              timers: protocol periods, probe timeouts, suspicion timeouts
    receive(now_ms, src, m)   a message from another member

and collects

    take_messages() -> [(dst_member, msg)]
    take_events()   -> [(now_ms, kind, member, incarnation)]   kind: alive | suspect | dead | refute

Failure detection, once per protocol period T at every member:
  1. ping the next member in a shuffled round-robin order (every member is probed once per
     n - 1 periods, so detection time is bounded, not just expected);
  2. no ack within ping_timeout: ask k other members to ping it for us (PingReq);
  3. no direct or indirect ack by the end of the period: mark it SUSPECT and start a suspicion timer;
  4. still suspected when the timer fires: mark it DEAD (confirmed).

A member that hears it is suspected (or declared dead) refutes by incrementing its incarnation
number and spreading ALIVE at the new incarnation, which overrides the suspicion everywhere.
Merge rule (also in gossip.proto): higher incarnation wins; at equal incarnation
DEAD > SUSPECT > ALIVE. Only a member itself increments its own incarnation, and a restarted
member rejoins with a higher incarnation than any of its earlier lives (the caller persists it).

Dissemination is infection-style: every state change goes into a bounded buffer, and each
message carries up to `max_piggyback` buffered updates; each update is sent
ceil(retransmit_mult * log2(n + 1)) times and then dropped (O(log n) rounds to reach everyone whp).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import IntEnum


class Status(IntEnum):  # values match dfl.gossip.MemberStatus in gossip.proto
    ALIVE = 1
    SUSPECT = 2
    DEAD = 3


@dataclass(frozen=True)
class Update:
    member: str
    addr: str
    status: Status
    incarnation: int


@dataclass(frozen=True)
class Ping:
    seq: int
    updates: tuple[Update, ...] = ()


@dataclass(frozen=True)
class Ack:
    seq: int
    updates: tuple[Update, ...] = ()


@dataclass(frozen=True)
class PingReq:
    seq: int
    target: str
    target_addr: str = ""
    updates: tuple[Update, ...] = ()


@dataclass(frozen=True)
class Join:
    member: Update


@dataclass(frozen=True)
class JoinReply:
    members: tuple[Update, ...]


Message = Ping | Ack | PingReq | Join | JoinReply


@dataclass
class SwimConfig:
    period_ms: int = 1000
    ping_timeout_ms: int = 300
    indirect_k: int = 3
    suspect_ms: int = 3000
    retransmit_mult: float = 3.0
    max_piggyback: int = 8

    @classmethod
    def from_cfg(cls, swim: dict) -> SwimConfig:
        """From the `gossip.swim` config block (seconds)."""
        return cls(period_ms=int(1000 * float(swim.get("period_s", 1.0))),
                   ping_timeout_ms=int(1000 * float(swim.get("ping_timeout_s", 0.3))),
                   indirect_k=int(swim.get("indirect_k", 3)),
                   suspect_ms=int(1000 * float(swim.get("suspect_s", 3.0))),
                   retransmit_mult=float(swim.get("retransmit_mult", 3.0)),
                   max_piggyback=int(swim.get("max_piggyback", 8)))


@dataclass
class Member:
    addr: str
    status: Status
    incarnation: int
    suspect_deadline: int | None = None


@dataclass
class _Probe:
    target: str
    seq: int
    direct_deadline: int
    end: int
    acked: bool = False
    indirect_sent: bool = False


def supersedes(new: Update, old: Member) -> bool:
    return (new.incarnation, int(new.status)) > (old.incarnation, int(old.status))


@dataclass
class SwimCore:
    member_id: str
    addr: str
    rng: random.Random
    cfg: SwimConfig = field(default_factory=SwimConfig)
    incarnation: int = 0
    members: dict[str, Member] = field(default_factory=dict)  # every other member ever heard of

    def __post_init__(self) -> None:
        self.members.pop(self.member_id, None)
        self.left = False
        self._out: list[tuple[str, Message]] = []
        self._events: list[tuple[int, str, str, int]] = []
        self._buffer: dict[str, list] = {}  # member -> [Update, sends left]
        self._seq = 0
        self._probe: _Probe | None = None
        self._next_period: int | None = None
        self._order: list[str] = []
        self._relays: dict[int, tuple[str, int, int]] = {}  # my seq -> (origin, origin's seq, expiry)
        self._gossip(self.me())

    @classmethod
    def with_members(cls, member_id: str, addrs: dict[str, str], rng: random.Random,
                     cfg: SwimConfig | None = None, incarnation: int = 0) -> SwimCore:
        """A member of a statically bootstrapped group: everyone starts ALIVE at incarnation 0."""
        members = {m: Member(a, Status.ALIVE, 0) for m, a in addrs.items() if m != member_id}
        return cls(member_id, addrs[member_id], rng, cfg or SwimConfig(), incarnation, members)

    # ------------------------------------------------------------------ views and outputs
    def me(self) -> Update:
        return Update(self.member_id, self.addr, Status.ALIVE, self.incarnation)

    def status_of(self, member: str) -> Status | None:
        if member == self.member_id:
            return Status.ALIVE
        m = self.members.get(member)
        return m.status if m else None

    def alive_members(self, include_suspect: bool = False) -> list[str]:
        ok = (Status.ALIVE, Status.SUSPECT) if include_suspect else (Status.ALIVE,)
        return sorted(m for m, s in self.members.items() if s.status in ok)

    def addr_of(self, member: str) -> str:
        return self.addr if member == self.member_id else self.members[member].addr

    def snapshot(self) -> tuple[Update, ...]:
        """The whole view, this member included (a JoinReply)."""
        rest = tuple(Update(m, s.addr, s.status, s.incarnation) for m, s in sorted(self.members.items()))
        return (self.me(), *rest)

    def take_messages(self) -> list[tuple[str, Message]]:
        out, self._out = self._out, []
        return out

    def take_events(self) -> list[tuple[int, str, str, int]]:
        out, self._events = self._events, []
        return out

    # ------------------------------------------------------------------ dissemination
    def _n(self) -> int:
        return 1 + sum(m.status != Status.DEAD for m in self.members.values())

    def _gossip(self, u: Update) -> None:
        sends = max(1, math.ceil(self.cfg.retransmit_mult * math.log2(self._n() + 1)))
        self._buffer[u.member] = [u, sends]

    def _piggyback(self) -> tuple[Update, ...]:
        """Up to max_piggyback buffered updates, least-sent first; each send uses one transmission."""
        items = sorted(self._buffer.items(), key=lambda kv: (-kv[1][1], kv[0]))[: self.cfg.max_piggyback]
        out = []
        for member, entry in items:
            out.append(entry[0])
            entry[1] -= 1
            if entry[1] <= 0:
                del self._buffer[member]
        return tuple(out)

    def _send(self, dst: str, msg: Message) -> None:
        self._out.append((dst, msg))

    def _event(self, now: int, kind: str, member: str, inc: int) -> None:
        self._events.append((now, kind, member, inc))

    def merge(self, now: int, u: Update) -> bool:
        """Apply one membership fact; returns True if it changed this member's view."""
        if u.member == self.member_id:
            if u.status != Status.ALIVE and u.incarnation >= self.incarnation and not self.left:
                self.incarnation = u.incarnation + 1  # refute: only we may raise our incarnation
                self._gossip(self.me())
                self._event(now, "refute", self.member_id, self.incarnation)
                return True
            return False
        m = self.members.get(u.member)
        if m is not None and not supersedes(u, m):
            return False
        was = None if m is None else m.status
        deadline = now + self.cfg.suspect_ms if u.status == Status.SUSPECT else None
        self.members[u.member] = Member(u.addr or (m.addr if m else ""), u.status, u.incarnation, deadline)
        self._gossip(u)
        if u.status != was:
            self._event(now, u.status.name.lower(), u.member, u.incarnation)
        if u.status != Status.DEAD and was in (None, Status.DEAD):
            self._order.insert(self.rng.randint(0, len(self._order)), u.member)
        return True

    def _merge_all(self, now: int, updates) -> None:
        for u in updates:
            self.merge(now, u)

    # Transport hooks for a request/response transport (dfl.gossip.node): a relayed probe there is
    # one PingReq RPC whose reply says whether the target acked, so the relay bypasses _relays.
    def merge_all(self, now: int, updates) -> None:
        if not self.left:
            self._merge_all(now, updates)

    def piggyback(self) -> tuple[Update, ...]:
        return self._piggyback()

    def indirect_ack(self, seq: int) -> None:
        """A PingReq relay reported that the probe target acked our probe `seq`."""
        p = self._probe
        if p is not None and p.seq == seq:
            p.acked = True

    # ------------------------------------------------------------------ inputs
    def join(self, seed: str, seed_addr: str = "") -> None:
        """Ask a known member to let us in; its JoinReply carries the whole group view."""
        if seed not in self.members:
            self.members[seed] = Member(seed_addr, Status.ALIVE, 0)
            self._order.append(seed)
        self._send(seed, Join(self.me()))

    def leave(self, now: int) -> None:
        """Voluntary leave: announce DEAD for ourselves to a few members, then go silent."""
        self._buffer.clear()
        self._gossip(Update(self.member_id, self.addr, Status.DEAD, self.incarnation))
        self.left = True
        peers = self.alive_members()
        for p in self.rng.sample(peers, min(len(peers), max(1, self.cfg.indirect_k))):
            self._send(p, Ping(self._next_seq(), self._piggyback()))

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def tick(self, now: int) -> None:
        if self.left:
            return
        cfg = self.cfg
        for mid, m in list(self.members.items()):
            if m.status == Status.SUSPECT and m.suspect_deadline is not None and now >= m.suspect_deadline:
                self.merge(now, Update(mid, m.addr, Status.DEAD, m.incarnation))
        for s, (_, _, expiry) in list(self._relays.items()):
            if now >= expiry:
                del self._relays[s]
        p = self._probe
        if p is not None:
            if not p.acked and not p.indirect_sent and now >= p.direct_deadline:
                p.indirect_sent = True
                helpers = [m for m in self.alive_members() if m != p.target]
                for h in self.rng.sample(helpers, min(cfg.indirect_k, len(helpers))):
                    self._send(h, PingReq(p.seq, p.target, self.members[p.target].addr, self._piggyback()))
            if now >= p.end:
                t = self.members.get(p.target)
                if not p.acked and t is not None and t.status == Status.ALIVE:
                    self.merge(now, Update(p.target, t.addr, Status.SUSPECT, t.incarnation))
                self._probe = None
        if self._next_period is None:
            self._next_period = now + self.rng.randrange(cfg.period_ms)  # desynchronise members
        if now >= self._next_period:
            self._next_period = max(self._next_period + cfg.period_ms, now + 1)
            target = self._next_target()
            if target is not None:
                seq = self._next_seq()
                self._probe = _Probe(target, seq, now + cfg.ping_timeout_ms, now + cfg.period_ms)
                updates = self._piggyback()
                t = self.members[target]
                if t.status == Status.SUSPECT:  # tell a suspect directly so it can refute (Lifeguard's "buddy")
                    sus = Update(target, t.addr, Status.SUSPECT, t.incarnation)
                    updates = (sus, *(u for u in updates if u.member != target))
                self._send(target, Ping(seq, updates))

    def _next_target(self) -> str | None:
        for _ in range(2):
            while self._order:
                m = self._order.pop(0)
                s = self.members.get(m)
                if s is not None and s.status != Status.DEAD:
                    return m
            live = self.alive_members(include_suspect=True)
            self.rng.shuffle(live)
            self._order = live
        return None

    def receive(self, now: int, src: str, msg: Message) -> None:
        if self.left:
            return
        if isinstance(msg, Ping):
            self._merge_all(now, msg.updates)
            self._send(src, Ack(msg.seq, self._piggyback()))
        elif isinstance(msg, Ack):
            self._merge_all(now, msg.updates)
            p = self._probe
            if p is not None and msg.seq == p.seq:
                p.acked = True
            elif msg.seq in self._relays:
                origin, oseq, _ = self._relays.pop(msg.seq)
                self._send(origin, Ack(oseq, self._piggyback()))
        elif isinstance(msg, PingReq):
            self._merge_all(now, msg.updates)
            if msg.target not in self.members and msg.target != self.member_id:
                self.merge(now, Update(msg.target, msg.target_addr, Status.ALIVE, 0))
            seq = self._next_seq()
            self._relays[seq] = (src, msg.seq, now + self.cfg.period_ms)
            self._send(msg.target, Ping(seq, self._piggyback()))
        elif isinstance(msg, Join):
            self.merge(now, msg.member)
            self._send(src, JoinReply(self.snapshot()))
        elif isinstance(msg, JoinReply):
            self._merge_all(now, msg.members)
        else:
            raise TypeError(msg)

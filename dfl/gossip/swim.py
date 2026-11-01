"""SWIM membership (Das, Gupta and Motivala, DSN 2002) on a simulated clock.

Every protocol period each live member pings one member, chosen round-robin over a shuffled
list. No ack within `timeout` -> it asks `k` others to ping-req the target on its behalf. Still no
ack by the end of the period -> the target becomes *suspect*; a suspect that does not refute
(by bumping its incarnation number) within `suspicion` is declared *dead*. Membership changes
travel piggybacked on pings and acks (infection-style), each update retransmitted about
lambda * log(n) times. Messages are lost independently with probability `loss`.

Crashed members simply stop answering. A live member wrongly suspected under message loss
refutes when the rumour reaches it; one wrongly declared dead is a false positive, counted.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

ALIVE, SUSPECT, DEAD = "alive", "suspect", "dead"


@dataclass
class Member:
    idx: int
    up: bool = True
    incarnation: int = 0
    # what this member believes about everyone: idx -> (state, incarnation, since)
    view: dict[int, tuple[str, int, float]] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)
    pos: int = 0
    gossip: dict[tuple[int, str, int], int] = field(default_factory=dict)  # update -> sends left


class Swim:
    def __init__(self, n: int, rng: np.random.Generator, period: float = 1.0, timeout: float = 0.2,
                 k: int = 3, suspicion_mult: float = 3.0, loss: float = 0.0, latency: float = 0.01, lam: float = 3.0):
        self.n, self.rng = n, rng
        self.period, self.timeout, self.k = period, timeout, k
        # Suspicion timeout scales with log(n) periods, as in SWIM's deployments (and memberlist).
        self.suspicion = suspicion_mult * max(1.0, math.log10(n + 1)) * period
        self.loss, self.latency = loss, latency
        self.retransmit = max(1, int(math.ceil(lam * math.log(n + 1))))
        self.members = [Member(i) for i in range(n)]
        for m in self.members:
            m.view = {j: (ALIVE, 0, 0.0) for j in range(n)}
            m.order = [int(j) for j in rng.permutation(n) if j != m.idx]
        self.now = 0.0
        self._q: list[tuple[float, int, str, tuple]] = []
        self._seq = 0
        self.crash_time: dict[int, float] = {}
        self.first_detect: dict[int, float] = {}     # crashed member -> first DEAD declaration
        self.all_detect: dict[int, float] = {}       # crashed member -> every live member knows
        self.false_positives: dict[int, float] = {}  # live member wrongly declared dead -> first time
        self.messages = 0
        self.pending: dict[tuple, bool] = {}  # probe -> acked
        for m in self.members:
            self._at(rng.uniform(0, period), "tick", (m.idx,))

    # ------------------------------------------------------------------ events
    def _at(self, t: float, kind: str, data: tuple) -> None:
        self._seq += 1
        heapq.heappush(self._q, (t, self._seq, kind, data))

    def run_until(self, t: float) -> None:
        while self._q and self._q[0][0] <= t:
            self.now, _, kind, data = heapq.heappop(self._q)
            getattr(self, f"_on_{kind}")(*data)
        self.now = t

    def crash(self, idx: int) -> None:
        self.members[idx].up = False
        self.crash_time[idx] = self.now

    def believed_alive(self, idx: int) -> set[int]:
        """Members `idx` has not declared dead (suspects still count: SWIM keeps using them)."""
        return {j for j, (s, _, _) in self.members[idx].view.items() if s != DEAD}

    # ------------------------------------------------------------------ messaging
    def _send(self, src: int, dst: int, kind: str, *payload) -> None:
        self.messages += 1
        if not self.members[src].up or self.rng.random() < self.loss:
            return
        self._at(self.now + self.latency, "deliver", (src, dst, kind, payload, self._piggyback(src)))

    def _piggyback(self, src: int) -> list[tuple[int, str, int]]:
        m = self.members[src]
        out = []
        for upd, left in sorted(m.gossip.items()):
            out.append(upd)
            if left <= 1:
                del m.gossip[upd]
            else:
                m.gossip[upd] = left - 1
        return out

    def _learn(self, at: int, upd: tuple[int, str, int]) -> None:
        """Apply a membership update with SWIM's precedence rules."""
        m = self.members[at]
        who, state, inc = upd
        if who == at:
            if state in (SUSPECT, DEAD) and inc >= m.incarnation and m.up:
                m.incarnation = inc + 1  # refute: "I am alive" with a higher incarnation
                self._spread(at, (at, ALIVE, m.incarnation))
            return
        cur, cinc, _ = m.view[who]
        if cur == DEAD:
            return
        newer = (state == DEAD or inc > cinc or (inc == cinc and state == SUSPECT and cur == ALIVE))
        if not newer:
            return
        m.view[who] = (state, inc, self.now)
        self._spread(at, upd)
        if state == SUSPECT:
            self._at(self.now + self.suspicion, "suspect_timeout", (at, who, inc))
        if state == DEAD:
            self._record_dead(at, who)

    def _spread(self, at: int, upd: tuple[int, str, int]) -> None:
        self.members[at].gossip[upd] = self.retransmit

    def _record_dead(self, at: int, who: int) -> None:
        if who in self.crash_time:
            self.first_detect.setdefault(who, self.now)
            live = [m for m in self.members if m.up]
            if who not in self.all_detect and all(m.view[who][0] == DEAD for m in live):
                self.all_detect[who] = self.now
        else:
            self.false_positives.setdefault(who, self.now)

    # ------------------------------------------------------------------ handlers
    def _on_tick(self, i: int) -> None:
        m = self.members[i]
        if not m.up:
            return
        self._at(self.now + self.period, "tick", (i,))
        candidates = [j for j in m.order if m.view[j][0] != DEAD]
        if not candidates:
            return
        target = candidates[m.pos % len(candidates)]
        m.pos += 1
        if m.pos % len(candidates) == 0:
            self.rng.shuffle(m.order)
        probe = (i, target, self.now)
        self.pending[probe] = False
        self._send(i, target, "ping", probe)
        self._at(self.now + self.timeout, "ping_timeout", (probe,))
        self._at(self.now + self.period * 0.999, "period_end", (probe,))

    def _on_ping_timeout(self, probe) -> None:
        if self.pending.get(probe):
            return
        i, target, _ = probe
        m = self.members[i]
        others = [j for j in m.order if j != target and m.view[j][0] == ALIVE]
        for j in self.rng.permutation(others)[: self.k]:
            self._send(i, int(j), "ping_req", probe)

    def _on_period_end(self, probe) -> None:
        acked = self.pending.pop(probe, False)
        i, target, _ = probe
        m = self.members[i]
        if acked or not m.up or m.view[target][0] != ALIVE:
            return
        self._learn(i, (target, SUSPECT, m.view[target][1]))

    def _on_suspect_timeout(self, at: int, who: int, inc: int) -> None:
        m = self.members[at]
        if not m.up:
            return
        state, cinc, _ = m.view[who]
        if state == SUSPECT and cinc == inc:
            self._learn(at, (who, DEAD, inc))

    def _on_deliver(self, src: int, dst: int, kind: str, payload: tuple, piggy: list) -> None:
        d = self.members[dst]
        if not d.up:
            return
        for upd in piggy:
            self._learn(dst, upd)
        if kind == "ping":
            self._send(dst, src, "ack", payload[0])
        elif kind == "ping_req":
            probe = payload[0]
            self._send(dst, probe[1], "ping_fwd", probe, dst)  # the target answers this helper
        elif kind == "ping_fwd":
            probe, relay = payload
            self._send(dst, relay, "ack_fwd", probe)
        elif kind == "ack_fwd":
            self._send(dst, payload[0][0], "ack", payload[0])
        elif kind == "ack":
            probe = payload[0]
            if probe in self.pending:
                self.pending[probe] = True

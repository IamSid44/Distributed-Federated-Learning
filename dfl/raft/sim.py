"""Deterministic randomized test harness for dfl.raft.core (the "Raft torture harness").

    python -m dfl.raft.sim --seeds 10000 [--nodes 3] [--workers 8]

Each seed builds a cluster on a simulated clock and an adversarial network:
messages are dropped, duplicated, delayed and reordered; partitions come and
go; nodes crash and restart keeping only their persistent Storage. Clients
keep proposing unique commands to whoever is leader. Checked continuously:

  S1 election safety       at most one leader per term
  S2 log matching          same (index, term) on two nodes => identical prefixes
                           (checked after every step, on the suffix each step changed)
  S3 leader completeness   a new leader's log holds every entry committed before it
  S4 state machine safety  no two nodes apply different commands at one index
  S5 applied = committed   every applied entry is in the applier's own log, in order
  L1 liveness after heal   once faults stop, the cluster commits new commands

A seed fully determines the run, so any failure is replayed exactly with
`--seeds <n> --first <seed> -v`.
"""

from __future__ import annotations

import argparse
import heapq
import random
import sys
from dataclasses import dataclass, field

from dfl.raft.core import Entry, RaftConfig, RaftCore, Role, Storage


class Violation(Exception):
    pass


class TrackingStorage(Storage):
    """Storage that remembers the lowest log index changed since the last S2 check."""

    def __init__(self) -> None:
        super().__init__()
        self.dirty: int | None = None

    def truncate_and_append(self, from_index: int, entries: list[Entry]) -> None:
        super().truncate_and_append(from_index, entries)
        self.dirty = from_index if self.dirty is None else min(self.dirty, from_index)


@dataclass
class SimConfig:
    nodes: int = 3
    duration_ms: int = 20_000        # chaotic phase
    heal_ms: int = 8_000             # quiet phase that must make progress
    tick_ms: int = 10
    delay_ms: tuple[int, int] = (1, 40)
    p_drop: float = 0.10
    p_dup: float = 0.05
    p_slow: float = 0.05             # a message takes up to 10x longer (reordering)
    crash_every_ms: tuple[int, int] = (500, 3_000)
    down_ms: tuple[int, int] = (50, 1_500)
    partition_every_ms: tuple[int, int] = (500, 4_000)
    partition_len_ms: tuple[int, int] = (100, 2_500)
    propose_every_ms: tuple[int, int] = (5, 60)
    crash_leader: bool = False       # crash the current leader rather than a random node
    max_batch: int = 64              # entries per AppendEntries; small values expose more interleavings
    check_quorum: bool = True        # deployment default; half the random profiles turn it off
    randomize: bool = True           # draw a fault profile per seed (see Cluster.__init__)


@dataclass(order=True)
class _Ev:
    t: int
    seq: int
    kind: str = field(compare=False)
    data: tuple = field(compare=False)


class Cluster:
    def __init__(self, seed: int, sc: SimConfig, verbose: bool = False):
        self.rng = random.Random(seed)
        if sc.randomize:
            sc = self._profile(sc, self.rng)
        self.seed, self.sc, self.verbose = seed, sc, verbose
        self.ids = [f"n{i}" for i in range(sc.nodes)]
        self.storage = {i: TrackingStorage() for i in self.ids}
        self.nodes: dict[str, RaftCore | None] = {}
        self.applied_upto: dict[str, int] = {}
        for i in self.ids:
            self._boot(i)
        self.now = 0
        self.q: list[_Ev] = []
        self.seq = 0
        self.groups: list[set[str]] | None = None  # None: fully connected
        self.faults = True
        self.next_cmd = 0
        # oracle state
        self.leaders: dict[int, str] = {}
        self.committed: dict[int, Entry] = {}        # index -> entry, as applied anywhere
        self.applied: dict[str, list[tuple[int, Entry]]] = {i: [] for i in self.ids}
        self.stats = {"msgs": 0, "dropped": 0, "crashes": 0, "partitions": 0, "elections": 0}

    @staticmethod
    def _profile(sc: SimConfig, r: random.Random) -> SimConfig:
        """Each seed gets its own fault profile, so the seed space covers calm networks,
        lossy ones, partition storms and a leader-killer that targets whoever leads.
        Uniformly random faults almost never produce the narrow interleavings behind the
        classic bugs (Figure 8 needs a leader to die right after replicating an old-term
        entry); killing leaders with short downtimes makes them common."""
        from dataclasses import replace

        killer = r.random() < 0.5
        return replace(
            sc,
            randomize=False,
            p_drop=r.uniform(0.0, 0.3),
            p_dup=r.uniform(0.0, 0.1),
            p_slow=r.uniform(0.0, 0.2),
            delay_ms=(1, r.randint(5, 100)),
            crash_leader=killer,
            # Full batches always carry a new leader's no-op along with older entries, which
            # hides commit-rule bugs; one- or two-entry batches let followers ack old-term
            # entries on their own.
            max_batch=r.choice([1, 2, 4, 64]),
            crash_every_ms=(50, r.randint(200, 800)) if killer else (300, r.randint(1000, 4000)),
            down_ms=(5, r.randint(50, 1500)),
            partition_every_ms=(200, r.randint(800, 5000)),
            partition_len_ms=(50, r.randint(200, 2500)),
            # CheckQuorum damps leader churn, and churn is what exposes some bugs, so half the
            # seeds run classic Raft. Drawn last, so the other per-seed draws are unchanged.
            check_quorum=r.random() < 0.5,
        )

    # ------------------------------------------------------------------ plumbing
    def _boot(self, nid: str) -> None:
        self.nodes[nid] = RaftCore(nid, self.ids, self.storage[nid], random.Random(self.rng.random()),
                                   RaftConfig(max_batch=self.sc.max_batch, check_quorum=self.sc.check_quorum))
        self.applied_upto[nid] = 0  # volatile: a restarted node re-applies from the start

    def _push(self, t: int, kind: str, *data) -> None:
        self.seq += 1
        heapq.heappush(self.q, _Ev(t, self.seq, kind, data))

    def _connected(self, a: str, b: str) -> bool:
        if self.groups is None:
            return True
        return any(a in g and b in g for g in self.groups)

    def log(self, *a) -> None:
        if self.verbose:
            print(f"[{self.now:>6}]", *a)

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        sc, r = self.sc, self.rng
        for t in range(0, sc.duration_ms + sc.heal_ms, sc.tick_ms):
            self._push(t, "tick")
        self._push(r.randint(*sc.crash_every_ms), "crash")
        self._push(r.randint(*sc.partition_every_ms), "partition")
        self._push(r.randint(*sc.propose_every_ms), "propose")
        self._push(sc.duration_ms, "heal")
        end = sc.duration_ms + sc.heal_ms
        committed_at_heal = None
        while self.q:
            ev = heapq.heappop(self.q)
            if ev.t > end:
                break
            self.now = ev.t
            getattr(self, f"_ev_{ev.kind}")(*ev.data)
            if ev.kind == "heal":
                committed_at_heal = len(self.committed)
            self._flush_and_check()
        self._check_logs()
        if committed_at_heal is not None and len(self.committed) <= committed_at_heal:
            raise Violation(f"L1: no progress in {sc.heal_ms} ms after faults stopped")
        max_term = max(s.term for s in self.storage.values())
        return {**self.stats, "committed": len(self.committed), "max_term": max_term}

    # ------------------------------------------------------------------ events
    def _ev_tick(self) -> None:
        for n in self.nodes.values():
            if n is not None:
                n.tick(self.now)

    def _ev_deliver(self, src: str, dst: str, msg) -> None:
        n = self.nodes.get(dst)
        if n is None or not self._connected(src, dst):
            self.stats["dropped"] += 1
            return
        n.receive(self.now, src, msg)

    def _ev_crash(self) -> None:
        if not self.faults:
            return
        alive = [i for i, n in self.nodes.items() if n is not None]
        leaders = [i for i in alive if self.nodes[i].role == Role.LEADER]
        if self.sc.crash_leader and leaders:
            alive = leaders
        if alive:
            victim = self.rng.choice(alive)
            self.nodes[victim] = None
            self.stats["crashes"] += 1
            self.log("CRASH", victim)
            self._push(self.now + self.rng.randint(*self.sc.down_ms), "restart", victim)
        self._push(self.now + self.rng.randint(*self.sc.crash_every_ms), "crash")

    def _ev_restart(self, nid: str) -> None:
        if self.nodes[nid] is None:
            self._boot(nid)
            self.applied[nid] = []
            self.log("RESTART", nid)

    def _ev_partition(self) -> None:
        if not self.faults:
            return
        ids = list(self.ids)
        self.rng.shuffle(ids)
        cut = self.rng.randint(1, len(ids) - 1)
        self.groups = [set(ids[:cut]), set(ids[cut:])]
        self.stats["partitions"] += 1
        self.log("PARTITION", self.groups)
        self._push(self.now + self.rng.randint(*self.sc.partition_len_ms), "unpartition")
        self._push(self.now + self.rng.randint(*self.sc.partition_every_ms), "partition")

    def _ev_unpartition(self) -> None:
        self.groups = None

    def _ev_heal(self) -> None:
        self.faults = False
        self.groups = None
        for nid, n in self.nodes.items():
            if n is None:
                self._boot(nid)
                self.applied[nid] = []
        self.log("HEAL")

    def _ev_propose(self) -> None:
        for n in self.nodes.values():
            if n is not None and n.role == Role.LEADER:
                self.next_cmd += 1
                n.propose(f"cmd{self.next_cmd}".encode())
                break
        self._push(self.now + self.rng.randint(*self.sc.propose_every_ms), "propose")

    # ------------------------------------------------------------------ outputs and checks
    def _flush_and_check(self) -> None:
        sc, r = self.sc, self.rng
        for nid, n in self.nodes.items():
            if n is None:
                continue
            if n.role == Role.LEADER:
                self._on_leader(nid, n)
            for dst, msg in n.take_messages():
                self.stats["msgs"] += 1
                if self.faults and r.random() < sc.p_drop:
                    self.stats["dropped"] += 1
                    continue
                copies = 2 if self.faults and r.random() < sc.p_dup else 1
                for _ in range(copies):
                    d = r.randint(*sc.delay_ms)
                    if self.faults and r.random() < sc.p_slow:
                        d *= r.randint(2, 10)
                    self._push(self.now + d, "deliver", nid, dst, msg)
            for idx, entry in n.take_committed():
                self._on_apply(nid, idx, entry)
        self._check_matching_incremental()

    def _check_matching_incremental(self) -> None:
        """S2 after every step. Log matching is equivalent to a local rule at each index k:
        equal terms at k imply equal entries at k and equal terms at k - 1. A step that changed
        node a's log from index i on can only break the rule at indices >= i, between a and
        any other node (crashed nodes included: their logs persist)."""
        for a, sa in self.storage.items():
            if sa.dirty is None:
                continue
            lo, sa.dirty = max(sa.dirty, 1), None
            la = sa.log
            for b, sb in self.storage.items():
                if b == a:
                    continue
                lb = sb.log
                for k in range(lo, min(len(la), len(lb)) + 1):
                    ea, eb = la[k - 1], lb[k - 1]
                    if ea.term != eb.term:
                        continue
                    if ea != eb or (k > 1 and la[k - 2].term != lb[k - 2].term):
                        raise Violation(f"S2: {a} and {b} agree on term at {k} but differ at or before it "
                                        f"(t={self.now})")

    def _on_leader(self, nid: str, n: RaftCore) -> None:
        prev = self.leaders.get(n.term)
        if prev is None:
            self.leaders[n.term] = nid
            self.stats["elections"] += 1
            self.log("LEADER", nid, "term", n.term)
            # S3: everything committed so far must already be in the new leader's log.
            for idx, e in self.committed.items():
                if idx > n.last_index or n.storage.log[idx - 1] != e:
                    raise Violation(f"S3: leader {nid} term {n.term} lacks committed entry {idx}")
        elif prev != nid:
            raise Violation(f"S1: two leaders in term {n.term}: {prev} and {nid}")

    def _on_apply(self, nid: str, idx: int, entry: Entry) -> None:
        if idx != self.applied_upto[nid] + 1:
            raise Violation(f"S5: {nid} applied {idx} after {self.applied_upto[nid]}")
        self.applied_upto[nid] = idx
        own = self.storage[nid].log
        if idx > len(own) or own[idx - 1] != entry:
            raise Violation(f"S5: {nid} applied an entry not in its own log at {idx}")
        seen = self.committed.get(idx)
        if seen is None:
            self.committed[idx] = entry
        elif seen != entry:
            raise Violation(f"S4: index {idx} applied as {seen} and as {entry}")

    def _check_logs(self) -> None:
        logs = {i: self.storage[i].log for i in self.ids}
        for a in self.ids:
            for b in self.ids:
                if a >= b:
                    continue
                la, lb = logs[a], logs[b]
                common = min(len(la), len(lb))
                # S2: find the highest index where terms agree; prefixes must be identical.
                for k in range(common, 0, -1):
                    if la[k - 1].term == lb[k - 1].term:
                        if la[:k] != lb[:k]:
                            raise Violation(f"S2: {a} and {b} agree on term at {k} but differ before")
                        break


def run_seed(seed: int, sc: SimConfig | None = None, verbose: bool = False) -> dict:
    return Cluster(seed, sc or SimConfig(), verbose).run()


def _worker(args: tuple[int, int, int]) -> tuple[int, str | None, dict]:
    seed, nodes, duration = args
    sc = SimConfig(nodes=nodes, duration_ms=duration)
    try:
        return seed, None, run_seed(seed, sc)
    except Violation as e:
        return seed, str(e), {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=3)
    ap.add_argument("--duration-ms", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--out", help="also write a JSON summary (seeds, passed, failed, totals, git SHA) to this file")
    a = ap.parse_args(argv)
    if a.verbose:
        for s in range(a.first, a.first + a.seeds):
            print(run_seed(s, SimConfig(nodes=a.nodes, duration_ms=a.duration_ms), verbose=True))
        return 0

    jobs = [(s, a.nodes, a.duration_ms) for s in range(a.first, a.first + a.seeds)]
    if a.workers > 1:
        from multiprocessing import Pool

        with Pool(a.workers) as pool:
            results = pool.map(_worker, jobs, chunksize=16)
    else:
        results = [_worker(j) for j in jobs]
    failures = [(s, err) for s, err, _ in results if err]
    ok = [st for _, err, st in results if not err]
    totals = {k: sum(st[k] for st in ok) for k in ("msgs", "dropped", "crashes", "partitions", "elections",
                                                   "committed")}
    print(f"seeds {a.first}..{a.first + a.seeds - 1}: {len(ok)} passed, {len(failures)} failed")
    print("totals:", totals)
    for s, err in failures[:20]:
        print(f"  seed {s}: {err}")
    if a.out:
        import json
        import platform
        import time
        from pathlib import Path

        from dfl.runs import git_sha

        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "nodes": a.nodes, "first": a.first, "seeds": a.seeds, "duration_ms": a.duration_ms,
            "passed": len(ok), "failed": len(failures), "failures": failures[:100], "totals": totals,
            "git": git_sha(), "host": platform.node(), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

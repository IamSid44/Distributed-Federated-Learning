"""Raft consensus as a pure state machine (Ongaro and Ousterhout 2014, Figure 2).

No sockets, threads or clocks live here. The caller feeds it three kinds of
input and collects its outputs:

    tick(now_ms)              timers: elections, heartbeats
    receive(now_ms, src, m)   a message from a peer
    propose(command)          leader only: append a client command

    take_messages()  -> [(dst, msg)]       to send
    take_committed() -> [(index, Entry)]   newly committed entries, in order, exactly once

Because it is pure, the same code runs under the deterministic simulator
(dfl/raft/sim.py, thousands of randomized seeds) and under the gRPC node
(dfl/raft/node.py). Persistent state goes through a Storage object, which must
make term, vote and log durable before the call that changed them returns.

Scope decisions, stated: fixed membership (no joint consensus), no log
compaction inside the core (the round state machine is snapshotted separately),
no pre-vote.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum


# ====================================================================== messages
@dataclass(frozen=True)
class Entry:
    term: int
    command: bytes  # b"" is the no-op a new leader appends (section 5.4.2)


@dataclass(frozen=True)
class RequestVote:
    term: int
    candidate: str
    last_log_index: int
    last_log_term: int


@dataclass(frozen=True)
class VoteReply:
    term: int
    granted: bool


@dataclass(frozen=True)
class AppendEntries:
    term: int
    leader: str
    prev_index: int
    prev_term: int
    entries: tuple[Entry, ...]
    leader_commit: int


@dataclass(frozen=True)
class AppendReply:
    term: int
    success: bool
    match_index: int = 0
    conflict_index: int = 0
    conflict_term: int = 0


Message = RequestVote | VoteReply | AppendEntries | AppendReply


# ====================================================================== storage
class Storage:
    """In-memory persistent state. Survives a simulated crash because the simulator keeps
    the object and builds a fresh RaftCore around it. FileStorage subclasses it with fsync."""

    def __init__(self) -> None:
        self.term = 0
        self.voted_for: str | None = None
        self.log: list[Entry] = []  # log[i] holds index i + 1

    def set_term_vote(self, term: int, voted_for: str | None) -> None:
        self.term, self.voted_for = term, voted_for

    def truncate_and_append(self, from_index: int, entries: list[Entry]) -> None:
        """Drop entries at indices >= from_index, then append `entries` starting there."""
        del self.log[from_index - 1 :]
        self.log.extend(entries)


class Role(StrEnum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


# ====================================================================== core
@dataclass
class RaftConfig:
    election_timeout_ms: tuple[int, int] = (150, 300)
    heartbeat_ms: int = 50
    max_batch: int = 64
    # CheckQuorum: a leader that has not heard from a majority within an election timeout steps
    # down, so a partitioned leader stops serving clients it can no longer commit for. Paired with
    # the section 6 rule (ignore RequestVote while a leader is known to be alive), which stops a
    # node rejoining after a partition from deposing a healthy leader with its inflated term.
    check_quorum: bool = True


@dataclass
class RaftCore:
    node_id: str
    peers: list[str]
    storage: Storage
    rng: random.Random
    cfg: RaftConfig = field(default_factory=RaftConfig)

    def __post_init__(self) -> None:
        self.peers = sorted(p for p in self.peers if p != self.node_id)
        self.role = Role.FOLLOWER
        self.leader_id: str | None = None
        self.commit_index = 0
        self.last_applied = 0
        self.noop_index = 0  # index of this node's no-op for its current leadership (0: not leader)
        self.votes: set[str] = set()
        self.next_index: dict[str, int] = {}
        self.match_index: dict[str, int] = {}
        self.election_deadline = 0
        self.heartbeat_due = 0
        self.last_leader_contact = -(10**12)  # when this follower last heard a current leader
        self.peer_contact: dict[str, int] = {}  # leader: last AppendReply from each peer
        self.quorum_check_due = 0
        self._out: list[tuple[str, Message]] = []
        self._started = False

    # ------------------------------------------------------------------ log helpers
    @property
    def term(self) -> int:
        return self.storage.term

    @property
    def last_index(self) -> int:
        return len(self.storage.log)

    def term_at(self, index: int) -> int:
        if index == 0:
            return 0
        return self.storage.log[index - 1].term

    @property
    def last_term(self) -> int:
        return self.term_at(self.last_index)

    def quorum(self) -> int:
        return (len(self.peers) + 1) // 2 + 1

    # ------------------------------------------------------------------ outputs
    def take_messages(self) -> list[tuple[str, Message]]:
        out, self._out = self._out, []
        return out

    def take_committed(self) -> list[tuple[int, Entry]]:
        out = []
        while self.last_applied < self.commit_index:
            self.last_applied += 1
            out.append((self.last_applied, self.storage.log[self.last_applied - 1]))
        return out

    # ------------------------------------------------------------------ timers
    def _reset_election_timer(self, now: int) -> None:
        lo, hi = self.cfg.election_timeout_ms
        self.election_deadline = now + self.rng.randint(lo, hi)

    def tick(self, now: int) -> None:
        if not self._started:
            self._started = True
            self._reset_election_timer(now)
            return
        if self.role == Role.LEADER:
            if self.cfg.check_quorum and now >= self.quorum_check_due:
                window = self.cfg.election_timeout_ms[1]
                heard = 1 + sum(now - t < window for t in self.peer_contact.values())
                if heard < self.quorum():
                    self.role = Role.FOLLOWER  # same term: stepping down never needs a new one
                    self.noop_index = 0  # bypasses _become_follower, so reset leadership state here
                    self.votes = set()
                    self.leader_id = None
                    self._reset_election_timer(now)
                    return
                self.quorum_check_due = now + window
            if now >= self.heartbeat_due:
                self._broadcast_append(now)
        elif now >= self.election_deadline:
            self._start_election(now)

    # ------------------------------------------------------------------ elections
    def ready(self) -> bool:
        """Leader whose no-op committed and was handed out by take_committed: every entry of
        earlier terms is committed and has been applied (B3)."""
        return (self.role == Role.LEADER and self.noop_index > 0
                and self.commit_index >= self.noop_index and self.last_applied == self.commit_index)

    def _become_follower(self, term: int, now: int) -> None:
        self.noop_index = 0
        if term > self.term:
            self.storage.set_term_vote(term, None)
        if self.role != Role.FOLLOWER:
            self._reset_election_timer(now)
        self.role = Role.FOLLOWER
        self.votes = set()

    def _start_election(self, now: int) -> None:
        self.noop_index = 0
        self.role = Role.CANDIDATE
        self.leader_id = None
        self.storage.set_term_vote(self.term + 1, self.node_id)
        self.votes = {self.node_id}
        self._reset_election_timer(now)
        req = RequestVote(self.term, self.node_id, self.last_index, self.last_term)
        for p in self.peers:
            self._out.append((p, req))
        if len(self.votes) >= self.quorum():  # single-node cluster
            self._become_leader(now)

    def _become_leader(self, now: int) -> None:
        self.role = Role.LEADER
        self.leader_id = self.node_id
        self.next_index = {p: self.last_index + 1 for p in self.peers}
        self.match_index = {p: 0 for p in self.peers}
        self.peer_contact = {p: now for p in self.peers}
        self.quorum_check_due = now + self.cfg.election_timeout_ms[1]
        # A no-op in the new term lets entries from earlier terms commit (section 5.4.2).
        self.storage.truncate_and_append(self.last_index + 1, [Entry(self.term, b"")])
        self.noop_index = self.last_index
        self._advance_commit()
        self._broadcast_append(now)

    def _on_request_vote(self, now: int, src: str, m: RequestVote) -> None:
        up_to_date = (m.last_log_term, m.last_log_index) >= (self.last_term, self.last_index)
        grant = (m.term == self.term and self.storage.voted_for in (None, m.candidate) and up_to_date)
        if grant:
            self.storage.set_term_vote(self.term, m.candidate)
            self._reset_election_timer(now)
        self._out.append((src, VoteReply(self.term, grant)))

    def _on_vote_reply(self, now: int, src: str, m: VoteReply) -> None:
        if self.role != Role.CANDIDATE or m.term != self.term or not m.granted:
            return
        self.votes.add(src)
        if len(self.votes) >= self.quorum():
            self._become_leader(now)

    # ------------------------------------------------------------------ replication
    def propose(self, command: bytes) -> int | None:
        """Append a command if leader; returns its log index, or None if not leader."""
        if self.role != Role.LEADER:
            return None
        if not command:
            raise ValueError("empty command is reserved for the leader no-op")
        self.storage.truncate_and_append(self.last_index + 1, [Entry(self.term, command)])
        self._advance_commit()  # single-node cluster commits immediately
        for p in self.peers:
            self._send_append(p)
        return self.last_index

    def _send_append(self, p: str) -> None:
        nxt = self.next_index[p]
        prev = nxt - 1
        entries = tuple(self.storage.log[prev : prev + self.cfg.max_batch])
        self._out.append((p, AppendEntries(self.term, self.node_id, prev, self.term_at(prev),
                                           entries, self.commit_index)))

    def _broadcast_append(self, now: int) -> None:
        for p in self.peers:
            self._send_append(p)
        self.heartbeat_due = now + self.cfg.heartbeat_ms

    def _on_append(self, now: int, src: str, m: AppendEntries) -> None:
        if m.term < self.term:
            self._out.append((src, AppendReply(self.term, False)))
            return
        # m.term == self.term here (higher terms were handled in receive()).
        if self.role != Role.FOLLOWER:
            self._become_follower(m.term, now)
        self.leader_id = m.leader
        self.last_leader_contact = now
        self._reset_election_timer(now)

        if m.prev_index > self.last_index:
            self._out.append((src, AppendReply(self.term, False, conflict_index=self.last_index + 1)))
            return
        if self.term_at(m.prev_index) != m.prev_term:
            ct = self.term_at(m.prev_index)
            first = m.prev_index
            while first > 1 and self.term_at(first - 1) == ct:
                first -= 1
            self._out.append((src, AppendReply(self.term, False, conflict_index=first, conflict_term=ct)))
            return

        # Append, truncating only at the first real conflict. A stale or reordered request
        # whose entries already match must never truncate entries that follow them.
        idx = m.prev_index
        for i, e in enumerate(m.entries):
            idx = m.prev_index + 1 + i
            if idx <= self.last_index:
                if self.term_at(idx) == e.term:
                    continue
                self.storage.truncate_and_append(idx, list(m.entries[i:]))
            else:
                self.storage.truncate_and_append(idx, list(m.entries[i:]))
            break
        match = m.prev_index + len(m.entries)
        if m.leader_commit > self.commit_index:
            # Only up to what this request proved matches the leader's log.
            self.commit_index = max(self.commit_index, min(m.leader_commit, match))
        self._out.append((src, AppendReply(self.term, True, match_index=match)))

    def _on_append_reply(self, now: int, src: str, m: AppendReply) -> None:
        if self.role != Role.LEADER or m.term != self.term:
            return
        self.peer_contact[src] = now
        if m.success:
            if m.match_index > self.match_index[src]:
                self.match_index[src] = m.match_index
            self.next_index[src] = max(self.next_index[src], m.match_index + 1)
            self._advance_commit()
            if self.next_index[src] <= self.last_index:
                self._send_append(src)  # more to ship
            return
        # Back up using the conflict hint (section 5.3, optimisation).
        nxt = m.conflict_index or 1
        if m.conflict_term:
            last_of_term = 0
            for i in range(self.last_index, 0, -1):
                if self.term_at(i) == m.conflict_term:
                    last_of_term = i
                    break
            if last_of_term:
                nxt = last_of_term + 1
        # Never move next_index past what this follower is known to match.
        self.next_index[src] = max(self.match_index[src] + 1, min(nxt, self.last_index + 1))
        self._send_append(src)

    def _advance_commit(self) -> None:
        for n in range(self.last_index, self.commit_index, -1):
            if self.term_at(n) != self.term:
                break  # only entries from the current term are committed by counting (5.4.2)
            replicas = 1 + sum(1 for p in self.peers if self.match_index.get(p, 0) >= n)
            if replicas >= self.quorum():
                self.commit_index = n
                return

    # ------------------------------------------------------------------ dispatch
    def receive(self, now: int, src: str, m: Message) -> None:
        if not self._started:
            self.tick(now)
        if isinstance(m, RequestVote) and m.term > self.term and self.cfg.check_quorum and (
                self.role == Role.LEADER
                or now - self.last_leader_contact < self.cfg.election_timeout_ms[0]):
            return  # section 6: a current leader is alive, so this vote request is disruptive
        if m.term > self.term:
            self._become_follower(m.term, now)
            self.leader_id = None
        if isinstance(m, RequestVote):
            self._on_request_vote(now, src, m)
        elif isinstance(m, VoteReply):
            self._on_vote_reply(now, src, m)
        elif isinstance(m, AppendEntries):
            self._on_append(now, src, m)
        elif isinstance(m, AppendReply):
            self._on_append_reply(now, src, m)

"""The round lifecycle as a replicated state machine (workflow section 6).

`apply` is the only way state changes, it is called with committed log entries
in log order, and it is deterministic: no clocks, no randomness, no I/O. Any
replica that applies the same entries reaches the same state, which is what
lets a new Raft leader pick up a round where the old one died.

Commands that are invalid in the current state (a second accept for the same
client, an accept for a closed round, ...) are recorded as rejected no-ops
rather than raising, so a bad proposal can never wedge the log. The leader
validates before proposing; `apply` re-validates so safety does not depend on it.

ChaosMark entries record that a failpoint fired (once per run, whichever replica gets
there); they never touch round state.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum

from dfl.common.hashing import json_hash
from dfl.proto import fl_pb2 as pb


class Phase(StrEnum):
    KEYS = "keys"
    COLLECTING = "collecting"
    SURVIVORS = "survivors_committed"
    AGGREGATED = "aggregated"
    COMMITTED = "committed"
    ABORTED = "aborted"


@dataclass
class Accepted:
    update_hash: str
    n_samples: int
    weight: float
    arrival_ms: int = 0  # leader wall clock at acceptance (timing only; not in accepted_set_hash)
    base_round: int = 0  # async FedBuff: round whose model the update was trained from (0 when sync)


@dataclass
class RoundState:
    round_id: int
    base_model_hash: str
    cohort: list[str]
    deadline_unix_ms: int
    config_hash: str
    secagg: bool
    phase: Phase
    accepted: dict[str, Accepted] = field(default_factory=dict)
    # SecAgg only. group_id -> {members, threshold, key_holders (U2) or None,
    # roster_hash, survivors or None, dropouts}. Plain JSON types, for snapshots.
    groups: dict[int, dict] = field(default_factory=dict)
    result_hash: str = ""
    accepted_set_hash: str = ""
    model_hash: str = ""
    abort_reason: str = ""
    opened_unix_ms: int = 0  # leader wall clock at open (timing only)

    @property
    def closed(self) -> bool:
        return self.phase in (Phase.COMMITTED, Phase.ABORTED)

    def accepted_set_digest(self) -> str:
        return accepted_set_hash(self.round_id, self.accepted)

    def staleness(self, base_round: int, rounds: dict[int, RoundState]) -> int:
        """Model versions between an async update's base round and this round: the rounds in
        [base_round, round_id) that committed. Deterministic from the log on every replica."""
        return sum(1 for rid in range(int(base_round), self.round_id)
                   if (x := rounds.get(rid)) is not None and x.phase == Phase.COMMITTED)

    def group_of(self, client_id: str) -> int | None:
        for gid, g in self.groups.items():
            if client_id in g["members"]:
                return gid
        return None


def accepted_set_hash(round_id: int, accepted: dict[str, Accepted]) -> str:
    """Hash of the accepted set in sorted client order; logged with AGGREGATED, checked by C3.
    An async base round (the input to the staleness discount) is bound in too, when set."""
    rows = [[c, a.update_hash, a.n_samples, a.weight] + ([a.base_round] if a.base_round else [])
            for c, a in sorted(accepted.items())]
    return json_hash([round_id, rows])


class RoundStateMachine:
    def __init__(self) -> None:
        self.rounds: dict[int, RoundState] = {}
        self.current: int | None = None          # the open round, if any
        self.model_hash: str = ""                # latest committed global model
        self.committed_rounds: int = 0
        self.next_round_id: int = 0
        self.applied_index: int = 0
        self.rejected: list[tuple[int, str]] = []  # (log index, reason), for checkers
        self.fired: set[tuple[int, str]] = set()   # (round_id, failpoint) already fired

    # ------------------------------------------------------------------ queries
    def open_round(self) -> RoundState | None:
        return self.rounds.get(self.current) if self.current is not None else None

    # ------------------------------------------------------------------ apply
    def apply(self, index: int, cmd: pb.RoundCommand) -> bool:
        """Apply one committed entry. Returns False if it was a rejected no-op."""
        if index <= self.applied_index:
            raise ValueError(f"entry {index} applied out of order (applied up to {self.applied_index})")
        self.applied_index = index
        kind = cmd.WhichOneof("cmd")
        handler = getattr(self, f"_apply_{kind}", None)
        if handler is None:
            return self._reject(index, f"unknown command {kind}")
        reason = handler(getattr(cmd, kind))
        if reason:
            return self._reject(index, reason)
        return True

    def _reject(self, index: int, reason: str) -> bool:
        self.rejected.append((index, reason))
        return False

    def _round(self, round_id: int, *, open_only: bool = True) -> RoundState | str:
        r = self.rounds.get(round_id)
        if r is None:
            return f"no round {round_id}"
        if open_only and r.closed:
            return f"round {round_id} is {r.phase}"
        return r

    def _apply_open(self, c: pb.OpenRound) -> str | None:
        if self.current is not None:
            return f"round {self.current} still open"
        if c.round_id != self.next_round_id:
            return f"round id {c.round_id} != expected {self.next_round_id}"
        if self.model_hash and c.base_model_hash != self.model_hash:
            return "base model is not the latest committed model"
        self.rounds[c.round_id] = RoundState(
            round_id=c.round_id,
            base_model_hash=c.base_model_hash,
            cohort=sorted(c.cohort),
            deadline_unix_ms=c.deadline_unix_ms,
            config_hash=c.config_hash,
            secagg=c.secagg,
            phase=Phase.KEYS if c.secagg else Phase.COLLECTING,
            opened_unix_ms=int(c.opened_unix_ms),
        )
        if c.secagg:
            seen: set[str] = set()
            for g in c.groups:
                members = sorted(g.members)
                if seen & set(members) or not set(members) <= set(c.cohort):
                    del self.rounds[c.round_id]
                    return "groups overlap or leave the cohort"
                seen |= set(members)
                self.rounds[c.round_id].groups[g.group_id] = {
                    "members": members, "threshold": int(g.threshold), "key_holders": None,
                    "roster_hash": "", "survivors": None, "dropouts": []}
            if not c.groups:
                del self.rounds[c.round_id]
                return "secagg round without groups"
        if not self.model_hash:  # genesis: the first round's base is the initial model
            self.model_hash = c.base_model_hash
        self.current = c.round_id
        self.next_round_id = c.round_id + 1
        return None

    def _apply_extend(self, c: pb.DeadlineExtended) -> str | None:
        r = self._round(c.round_id)
        if isinstance(r, str):
            return r
        if r.phase not in (Phase.KEYS, Phase.COLLECTING):
            return f"cannot extend in phase {r.phase}"
        r.deadline_unix_ms = max(r.deadline_unix_ms, c.deadline_unix_ms)
        return None

    def _apply_keys(self, c: pb.KeysCommitted) -> str | None:
        r = self._round(c.round_id)
        if isinstance(r, str):
            return r
        if r.phase != Phase.KEYS:
            return f"keys in phase {r.phase}"
        g = r.groups.get(c.group_id)
        if g is None or g["key_holders"] is not None:
            return f"group {c.group_id} unknown or keys already committed"
        if not set(c.key_holders) <= set(g["members"]):
            return "key holders outside the group"
        g["key_holders"], g["roster_hash"] = sorted(c.key_holders), c.roster_hash
        if all(x["key_holders"] is not None for x in r.groups.values()):
            r.phase = Phase.COLLECTING  # every member now knows exactly whom it masks against
        return None

    def _apply_accept(self, c: pb.UpdateAccepted) -> str | None:
        r = self._round(c.round_id)
        if isinstance(r, str):
            return r
        if r.phase != Phase.COLLECTING:
            return f"accept in phase {r.phase}"
        if c.client_id not in r.cohort:
            return f"{c.client_id} not in cohort"
        if c.client_id in r.accepted:  # at most once per round (C2), whatever the leader did
            return f"{c.client_id} already accepted"
        if c.weight <= 0:
            return "non-positive weight"
        if c.base_round > c.round_id:
            return f"base round {c.base_round} after round {c.round_id}"
        if r.secagg:
            g = r.groups.get(r.group_of(c.client_id))
            if g is None or c.client_id not in (g["key_holders"] or []):
                return f"{c.client_id} is not a key holder of its group"
            if g["survivors"] is not None:
                return f"{c.client_id}: its group's survivor set is already committed"
        r.accepted[c.client_id] = Accepted(c.update_hash, int(c.n_samples), float(c.weight),
                                           int(c.arrival_ms), int(c.base_round))
        return None

    def _apply_survivors(self, c: pb.SurvivorsCommitted) -> str | None:
        """Fixes S and D for one group. After this, no input from the group is accepted and
        unmask requests may name only these sets (consensus-backed unmasking, section 6)."""
        r = self._round(c.round_id)
        if isinstance(r, str):
            return r
        if not r.secagg or r.phase != Phase.COLLECTING:
            return f"survivors in phase {r.phase}"
        g = r.groups.get(c.group_id)
        if g is None or g["survivors"] is not None:
            return f"group {c.group_id} unknown or survivors already committed"
        holders = set(g["key_holders"] or [])
        S, D = set(c.survivors), set(c.dropouts)
        if S & D or (S | D) != holders or not S <= set(r.accepted):
            return "survivor/dropout sets must partition U2, and survivors must be accepted"
        g["survivors"], g["dropouts"] = sorted(S), sorted(D)
        if all(x["survivors"] is not None for x in r.groups.values()):
            r.phase = Phase.SURVIVORS
        return None

    def _apply_aggregated(self, c: pb.Aggregated) -> str | None:
        r = self._round(c.round_id)
        if isinstance(r, str):
            return r
        # Plain rounds aggregate straight from COLLECTING. A SecAgg round must first have every
        # group's survivor set in the log, so a faulty leader cannot close a masked round unmasked.
        expected = Phase.SURVIVORS if r.secagg else Phase.COLLECTING
        if r.phase != expected:
            return f"aggregated in phase {r.phase}"
        if c.accepted_set_hash != r.accepted_set_digest():
            return "accepted set hash does not match the log"
        r.result_hash, r.accepted_set_hash = c.result_hash, c.accepted_set_hash
        r.phase = Phase.AGGREGATED
        return None

    def _apply_committed(self, c: pb.Committed) -> str | None:
        r = self._round(c.round_id)
        if isinstance(r, str):
            return r
        if r.phase != Phase.AGGREGATED:
            return f"commit in phase {r.phase}"
        if c.accepted_count != len(r.accepted):
            return "accepted count mismatch"
        r.model_hash = c.model_hash
        r.phase = Phase.COMMITTED
        self.model_hash = c.model_hash
        self.committed_rounds += 1
        self.current = None
        return None

    def _apply_aborted(self, c: pb.Aborted) -> str | None:
        r = self._round(c.round_id)
        if isinstance(r, str):
            return r
        r.phase = Phase.ABORTED
        r.abort_reason = c.reason
        self.current = None
        return None

    def _apply_chaos(self, c: pb.ChaosMark) -> str | None:
        key = (int(c.round_id), c.point)
        if key in self.fired:
            return f"failpoint {c.point}@{c.round_id} already fired"
        self.fired.add(key)
        return None

    # ------------------------------------------------------------------ snapshots
    def snapshot(self) -> bytes:
        state = {
            "rounds": {k: {**asdict(v), "phase": v.phase.value} for k, v in self.rounds.items()},
            "current": self.current,
            "model_hash": self.model_hash,
            "committed_rounds": self.committed_rounds,
            "next_round_id": self.next_round_id,
            "applied_index": self.applied_index,
            "rejected": self.rejected,
            "fired": sorted([r, p] for r, p in self.fired),
        }
        return json.dumps(state, sort_keys=True).encode()

    @classmethod
    def restore(cls, data: bytes) -> RoundStateMachine:
        s = json.loads(data)
        sm = cls()
        for k, v in s["rounds"].items():
            v["phase"] = Phase(v["phase"])
            v["accepted"] = {c: Accepted(**a) for c, a in v["accepted"].items()}
            v["groups"] = {int(g): x for g, x in v.get("groups", {}).items()}  # JSON keys are strings
            sm.rounds[int(k)] = RoundState(**v)
        sm.current = s["current"]
        sm.model_hash = s["model_hash"]
        sm.committed_rounds = s["committed_rounds"]
        sm.next_round_id = s["next_round_id"]
        sm.applied_index = s["applied_index"]
        sm.rejected = [tuple(x) for x in s["rejected"]]
        sm.fired = {(int(r), p) for r, p in s.get("fired", [])}
        return sm

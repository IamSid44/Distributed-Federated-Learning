"""The replicated log the coordinator proposes round transitions to.

`propose(cmd)` returns only after the entry is committed (durable, and for Raft
replicated on a majority) and applied to the state machine. The coordinator
never acts on a transition before that, which is the single rule that makes
failover, idempotency and SecAgg safety work. An entry that commits but that the
state machine rejects as invalid raises CommandRejected: it is in the log, but it
changed nothing, so the caller must not act as if it had (B1).

`wait_ready()` returns once a new leader's own no-op has committed and every
entry before it is applied, i.e. once the state machine reflects everything any
earlier leader committed (B3). A leader must not read round state before that.

LocalLog is the single-node implementation: entries are fsynced to an
append-only file and replayed on restart, and the term is bumped on every
restart so messages fenced with an old term are refused. RaftLog (dfl/raft/)
provides the same interface over three replicas.
"""

from __future__ import annotations

import asyncio
import os
import struct
from abc import ABC, abstractmethod
from pathlib import Path

from dfl.coordinator.state import RoundStateMachine
from dfl.obs import emit
from dfl.proto import fl_pb2 as pb
from dfl.raft.storage import fsync_dir


class NotLeader(Exception):
    def __init__(self, leader_hint: str = ""):
        super().__init__(f"not leader (hint: {leader_hint or 'unknown'})")
        self.leader_hint = leader_hint


class CommandRejected(Exception):
    """The entry committed at `index`, but the state machine refused it (a logged no-op)."""

    def __init__(self, index: int, reason: str):
        super().__init__(f"entry {index} rejected: {reason}")
        self.index, self.reason = index, reason


class ProposeTimeout(Exception):
    """No commit within the timeout. Unlike NotLeader the outcome is unknown: the entry may
    still commit later, so the caller must re-read the log before acting."""

    def __init__(self, index: int, leader_hint: str = ""):
        super().__init__(f"entry {index} not committed in time")
        self.index, self.leader_hint = index, leader_hint


def emit_applied(node: str, sm: RoundStateMachine, index: int, cmd: pb.RoundCommand | None, ok: bool) -> None:
    """One `applied` event per entry per replica, so live checkers can compare replicas."""
    kind = cmd.WhichOneof("cmd") if cmd is not None else "noop"
    rid = getattr(getattr(cmd, kind), "round_id", None) if cmd is not None and kind else None
    r = sm.rounds.get(rid) if rid is not None else None
    extra = {}
    if kind in ("keys", "survivors"):
        extra["group"] = int(getattr(cmd, kind).group_id)
    elif kind == "open" and r is not None:
        extra["secagg"] = r.secagg
    elif kind == "committed" and r is not None:  # inputs that reached the aggregate (checker C6)
        extra["inputs"] = sum(len(g["survivors"]) for g in r.groups.values()
                              if len(g["survivors"] or []) >= g["threshold"]) if r.secagg else len(r.accepted)
    emit.emit("applied", node=node, index=index, kind=kind, round=rid, ok=ok,
              model_hash=sm.model_hash, deadline=r.deadline_unix_ms if r else None,
              phase=r.phase.value if r else None, **extra)


class ReplicatedLog(ABC):
    sm: RoundStateMachine

    @property
    @abstractmethod
    def term(self) -> int: ...

    @property
    @abstractmethod
    def is_leader(self) -> bool: ...

    @property
    def leader_hint(self) -> str:
        return ""

    @abstractmethod
    async def propose(self, cmd: pb.RoundCommand) -> int:
        """Commit and apply `cmd`; return its log index. Raises NotLeader, ProposeTimeout or
        CommandRejected."""

    async def wait_ready(self) -> None:
        """Return once this leader's state machine holds everything committed before its term."""
        return None  # a single-node log applies synchronously: always ready


class LocalLog(ReplicatedLog):
    _HDR = struct.Struct("<I")

    def __init__(self, root: str | Path, node_id: str = "coord-1"):
        self.node_id = node_id
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sm = RoundStateMachine()
        self._lock = asyncio.Lock()
        term_file = self.root / "term"
        self._term = int(term_file.read_text()) + 1 if term_file.exists() else 1
        _atomic_write(term_file, str(self._term).encode())
        self._path = self.root / "log.bin"
        self._index = 0
        self._replay()
        self._f = self._path.open("ab")

    @property
    def term(self) -> int:
        return self._term

    @property
    def is_leader(self) -> bool:
        return True

    def _replay(self) -> None:
        if not self._path.exists():
            return
        data = self._path.read_bytes()
        off = 0
        while off + self._HDR.size <= len(data):
            (n,) = self._HDR.unpack_from(data, off)
            if off + self._HDR.size + n > len(data):
                break  # torn final write from a crash: drop it
            cmd = pb.RoundCommand.FromString(data[off + self._HDR.size : off + self._HDR.size + n])
            self._index += 1
            ok = self.sm.apply(self._index, cmd)
            emit_applied(self.node_id, self.sm, self._index, cmd, ok)
            off += self._HDR.size + n
        if off < len(data):
            with self._path.open("r+b") as f:
                f.truncate(off)

    async def propose(self, cmd: pb.RoundCommand) -> int:
        async with self._lock:
            body = cmd.SerializeToString()
            self._f.write(self._HDR.pack(len(body)) + body)
            self._f.flush()
            os.fsync(self._f.fileno())
            self._index += 1
            ok = self.sm.apply(self._index, cmd)
            emit_applied(self.node_id, self.sm, self._index, cmd, ok)
            if not ok:
                raise CommandRejected(self._index, self.sm.rejected[-1][1])
            return self._index

    def close(self) -> None:
        self._f.close()


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


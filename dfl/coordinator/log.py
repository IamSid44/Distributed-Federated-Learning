"""The replicated log the coordinator proposes round transitions to.

`propose(cmd)` returns only after the entry is committed (durable, and for Raft
replicated on a majority) and applied to the state machine. The coordinator
never acts on a transition before that, which is the single rule that makes
failover, idempotency and SecAgg safety work.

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
from dfl.proto import fl_pb2 as pb


class NotLeader(Exception):
    def __init__(self, leader_hint: str = ""):
        super().__init__(f"not leader (hint: {leader_hint or 'unknown'})")
        self.leader_hint = leader_hint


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
        """Commit and apply `cmd`; return its log index. Raises NotLeader."""


class LocalLog(ReplicatedLog):
    _HDR = struct.Struct("<I")

    def __init__(self, root: str | Path):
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
            self.sm.apply(self._index, cmd)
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
            self.sm.apply(self._index, cmd)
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

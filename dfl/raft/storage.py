"""Durable Raft storage: term and vote in one file, the log in another, both fsynced.

Raft's safety argument assumes term, vote and log survive a crash, so every
mutation is on disk before the method returns. Appends go to the end of an
append-only file. Truncation (a follower discarding a conflicting suffix) is
rare, so it rewrites the file atomically instead of complicating the format.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

from dfl.raft.core import Entry, Storage

_REC = struct.Struct("<QI")  # term, command length


def fsync_dir(path: Path) -> None:
    """Make a rename durable. POSIX only: Windows cannot open a directory for fsync."""
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)  # the rename itself must survive a crash


class FileStorage(Storage):
    def __init__(self, root: str | Path):
        super().__init__()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        fsync_dir(self.root.parent)
        self._meta = self.root / "raft_meta.json"
        self._logf = self.root / "raft_log.bin"
        if self._meta.exists():
            m = json.loads(self._meta.read_text())
            self.term, self.voted_for = int(m["term"]), m["voted_for"]
        if self._logf.exists():
            self.log = self._read_log()
        new_log = not self._logf.exists()
        self._fh = self._logf.open("ab")
        if new_log:
            fsync_dir(self.root)  # a freshly created log file's directory entry

    def _read_log(self) -> list[Entry]:
        data = self._logf.read_bytes()
        out, off = [], 0
        while off + _REC.size <= len(data):
            term, n = _REC.unpack_from(data, off)
            if off + _REC.size + n > len(data):
                break  # torn tail from a crash mid-append: that entry was never acknowledged
            out.append(Entry(term, data[off + _REC.size : off + _REC.size + n]))
            off += _REC.size + n
        if off < len(data):
            with self._logf.open("r+b") as f:
                f.truncate(off)
        return out

    def set_term_vote(self, term: int, voted_for: str | None) -> None:
        _fsync_write(self._meta, json.dumps({"term": term, "voted_for": voted_for}).encode())
        super().set_term_vote(term, voted_for)

    def truncate_and_append(self, from_index: int, entries: list[Entry]) -> None:
        if from_index <= len(self.log):  # real truncation: rewrite the whole file atomically
            super().truncate_and_append(from_index, entries)
            self._fh.close()
            _fsync_write(self._logf, b"".join(_REC.pack(e.term, len(e.command)) + e.command
                                              for e in self.log))
            self._fh = self._logf.open("ab")
            return
        self._fh.write(b"".join(_REC.pack(e.term, len(e.command)) + e.command for e in entries))
        self._fh.flush()
        os.fsync(self._fh.fileno())
        super().truncate_and_append(from_index, entries)

    def close(self) -> None:
        self._fh.close()

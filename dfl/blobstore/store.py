"""Content-addressed blob storage on local disk (one blob node's storage layer).

key = SHA-256 of the bytes. Consequences we rely on:
  - put is idempotent: the same bytes always land at the same key;
  - a reader verifies what it got, so a corrupted or stale blob is detected, never trained on;
  - writes are atomic (temp file + rename), so a crash mid-write never leaves a
    partial blob under a valid key.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


class BlobCorrupted(Exception):
    pass


class BlobStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, sha: str) -> Path:
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(f"not a sha256 hex digest: {sha!r}")
        return self.root / sha[:2] / sha

    def has(self, sha: str) -> bool:
        return self._path(sha).exists()

    def put(self, data: bytes, expected_sha: str | None = None) -> str:
        sha = hashlib.sha256(data).hexdigest()
        if expected_sha is not None and expected_sha != sha:
            raise BlobCorrupted(f"content hashes to {sha[:12]}, sender claimed {expected_sha[:12]}")
        path = self._path(sha)
        if path.exists():
            return sha  # idempotent
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return sha

    def get(self, sha: str) -> bytes:
        data = self._path(sha).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise BlobCorrupted(f"blob {sha[:12]} on disk does not match its key")
        return data

    def delete(self, sha: str) -> None:
        self._path(sha).unlink(missing_ok=True)

    def keys(self) -> list[str]:
        return sorted(p.name for p in self.root.glob("??/*") if not p.name.startswith(".tmp-"))

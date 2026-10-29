"""Client-side view of the replicated blob store: try nodes in order until one answers."""

from __future__ import annotations

import logging

import grpc

from dfl.blobstore.service import BlobClient
from dfl.blobstore.store import BlobCorrupted

log = logging.getLogger("dfl.blobpool")


class BlobUnavailable(Exception):
    pass


class BlobPool:
    def __init__(self, addresses: list[str], timeout: float = 30.0):
        self.clients = [BlobClient(a, timeout) for a in addresses]

    def put(self, data: bytes, kind: str = "") -> tuple[str, int]:
        """Store `data`; returns (sha256, replica count). Degraded writes (1 replica) are logged."""
        errors = []
        for c in self.clients:
            try:
                sha, replicas = c.put(data, kind)
                if replicas < len(self.clients):
                    log.warning("degraded write %s: %d of %d replicas", sha[:12], replicas, len(self.clients))
                return sha, replicas
            except (grpc.RpcError, BlobCorrupted) as e:
                errors.append(f"{c.address}: {e}")
        raise BlobUnavailable("; ".join(errors))

    def get(self, sha: str) -> bytes:
        errors = []
        for c in self.clients:
            try:
                return c.get(sha)
            except grpc.RpcError as e:
                errors.append(f"{c.address}: {e.code().name}")
            except BlobCorrupted as e:
                errors.append(f"{c.address}: {e}")
        raise BlobUnavailable(f"blob {sha[:12]} unavailable: " + "; ".join(errors))

    def has(self, sha: str) -> bool:
        for c in self.clients:
            try:
                if c.has([sha])[0]:
                    return True
            except grpc.RpcError:
                continue
        return False

    def close(self) -> None:
        for c in self.clients:
            c.close()

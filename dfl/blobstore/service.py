"""BlobStore gRPC service and client.

A put streams 1 MB chunks; the final chunk carries the claimed SHA-256 and the
node verifies it before storing. A node configured with peers forwards each new
blob to them and reports how many replicas hold it, so the writer can tell a
fully replicated write (2 of 2) from a degraded one (1 of 2).

    python -m dfl.blobstore.service --port 7100 --root data/blob1 --peers localhost:7101
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from concurrent import futures

import grpc

from dfl.blobstore.store import BlobCorrupted, BlobStore
from dfl.common.routes import route
from dfl.proto import fl_pb2 as pb
from dfl.proto import fl_pb2_grpc as rpc

CHUNK = 1 << 20
GRPC_OPTIONS = [
    ("grpc.max_send_message_length", 64 << 20),
    ("grpc.max_receive_message_length", 64 << 20),
]
log = logging.getLogger("dfl.blob")


def _chunks(data: bytes, sha: str, kind: str = "") -> Iterator[pb.BlobChunk]:
    if not data:
        yield pb.BlobChunk(data=b"", offset=0, sha256=sha, last=True, kind=kind)
        return
    for off in range(0, len(data), CHUNK):
        last = off + CHUNK >= len(data)
        yield pb.BlobChunk(data=data[off : off + CHUNK], offset=off, sha256=sha if last else "",
                           last=last, kind=kind)


class BlobClient:
    """Talks to one blob node. `put` returns (sha, replica count)."""

    def __init__(self, address: str, timeout: float = 30.0):
        self.address = address
        self.channel = grpc.insecure_channel(route(address), options=GRPC_OPTIONS)
        self.stub = rpc.BlobStoreStub(self.channel)
        self.timeout = timeout

    def put(self, data: bytes, kind: str = "", replicate: bool = True) -> tuple[str, int]:
        import hashlib

        sha = hashlib.sha256(data).hexdigest()
        md = (("x-replicate", "1" if replicate else "0"),)
        reply = self.stub.PutBlob(_chunks(data, sha, kind), timeout=self.timeout, metadata=md)
        if reply.ack.status != pb.ACCEPTED:
            raise BlobCorrupted(f"put rejected by {self.address}: {reply.ack.detail}")
        return reply.sha256, reply.replicas

    def get(self, sha: str) -> bytes:
        import hashlib

        buf = bytearray()
        for ch in self.stub.GetBlob(pb.GetBlobRequest(sha256=sha), timeout=self.timeout):
            buf += ch.data
        data = bytes(buf)
        if hashlib.sha256(data).hexdigest() != sha:
            raise BlobCorrupted(f"blob {sha[:12]} from {self.address} failed verification")
        return data

    def has(self, shas: list[str]) -> list[bool]:
        return list(self.stub.HasBlob(pb.HasBlobRequest(sha256=shas), timeout=self.timeout).present)

    def close(self) -> None:
        self.channel.close()


class BlobService(rpc.BlobStoreServicer):
    def __init__(self, store: BlobStore, peers: list[str]):
        self.store = store
        self.peers = [BlobClient(p, timeout=10.0) for p in peers]

    def PutBlob(self, request_iterator, context):  # noqa: N802
        buf = bytearray()
        claimed, kind = "", ""
        for ch in request_iterator:
            if ch.offset != len(buf):
                return pb.PutBlobReply(ack=pb.Ack(status=pb.REJECTED_BAD_HASH, detail="chunk gap"))
            buf += ch.data
            kind = ch.kind or kind
            if ch.last:
                claimed = ch.sha256
        data = bytes(buf)
        try:
            sha = self.store.put(data, expected_sha=claimed or None)
        except BlobCorrupted as e:
            return pb.PutBlobReply(ack=pb.Ack(status=pb.REJECTED_BAD_HASH, detail=str(e)))

        replicas = 1
        replicate = dict(context.invocation_metadata()).get("x-replicate", "1") == "1"
        if replicate:
            for peer in self.peers:
                try:
                    peer.put(data, kind, replicate=False)
                    replicas += 1
                except grpc.RpcError as e:
                    log.warning("replication of %s to %s failed: %s", sha[:12], peer.address, e.code())
        return pb.PutBlobReply(ack=pb.Ack(status=pb.ACCEPTED), sha256=sha, size=len(data),
                               replicas=replicas)

    def GetBlob(self, request, context):  # noqa: N802
        sha = request.sha256
        if not self.store.has(sha):
            # Read repair: a node that missed a write while down fetches it from a peer.
            for peer in self.peers:
                try:
                    self.store.put(peer.get(sha), expected_sha=sha)
                    break
                except (grpc.RpcError, BlobCorrupted):
                    continue
            else:
                context.abort(grpc.StatusCode.NOT_FOUND, f"no blob {sha[:12]}")
        try:
            data = self.store.get(sha)
        except BlobCorrupted as e:
            context.abort(grpc.StatusCode.DATA_LOSS, str(e))
        for off in range(0, max(len(data), 1), CHUNK):
            yield pb.BlobChunk(data=data[off : off + CHUNK], offset=off, sha256=sha,
                               last=off + CHUNK >= len(data))

    def HasBlob(self, request, context):  # noqa: N802
        return pb.HasBlobReply(present=[self.store.has(s) for s in request.sha256])


def serve(port: int, root: str, peers: list[str], block: bool = True) -> grpc.Server:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16), options=GRPC_OPTIONS)
    rpc.add_BlobStoreServicer_to_server(BlobService(BlobStore(root), peers), server)
    server.add_insecure_port(f"0.0.0.0:{port}")
    server.start()
    log.info("blob node on :%d root=%s peers=%s", port, root, peers)
    if block:
        server.wait_for_termination()
    return server


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--peers", nargs="*", default=[])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    serve(a.port, a.root, a.peers)


if __name__ == "__main__":
    main()

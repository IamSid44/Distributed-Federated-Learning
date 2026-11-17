"""BlobStore gRPC service and client.

A put streams 1 MB chunks; the final chunk carries the claimed SHA-256 and the
node verifies it before storing. A node configured with peers forwards each new
blob to them and reports how many replicas hold it, so the writer can tell a
fully replicated write (2 of 2) from a degraded one (1 of 2).

Anti-entropy: on start and then every `anti_entropy_s`, a node asks each peer for its
manifest (GetBlob of the reserved name MANIFEST: the space-separated keys it holds, with
the SHA-256 of that listing on the last chunk), pulls every blob it lacks and verifies each
against its key. A node that was down during a degraded write therefore re-replicates it
on restart, without waiting for a reader to trigger read repair.

    python -m dfl.blobstore.service --port 7100 --root data/blob1 --peers localhost:7101
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import threading
from collections.abc import Iterator
from concurrent import futures

import grpc

from dfl.blobstore.store import BlobCorrupted, BlobStore
from dfl.net.routes import resolve
from dfl.obs import emit
from dfl.proto import fl_pb2 as pb
from dfl.proto import fl_pb2_grpc as rpc

CHUNK = 1 << 20
GRPC_OPTIONS = [
    ("grpc.max_send_message_length", 64 << 20),
    ("grpc.max_receive_message_length", 64 << 20),
]
log = logging.getLogger("dfl.blob")
MANIFEST = "manifest"  # reserved GetBlob name: the list of keys a node holds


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
        self.address = address  # logical; dialled through dfl.net.routes
        self.channel = grpc.insecure_channel(resolve(address), options=GRPC_OPTIONS)
        self.stub = rpc.BlobStoreStub(self.channel)
        self.timeout = timeout

    def put(self, data: bytes, kind: str = "", replicate: bool = True) -> tuple[str, int]:
        sha = hashlib.sha256(data).hexdigest()
        md = (("x-replicate", "1" if replicate else "0"),)
        reply = self.stub.PutBlob(_chunks(data, sha, kind), timeout=self.timeout, metadata=md)
        if reply.ack.status != pb.ACCEPTED:
            raise BlobCorrupted(f"put rejected by {self.address}: {reply.ack.detail}")
        return reply.sha256, reply.replicas

    def get(self, sha: str) -> bytes:
        buf = bytearray()
        for ch in self.stub.GetBlob(pb.GetBlobRequest(sha256=sha), timeout=self.timeout):
            buf += ch.data
        data = bytes(buf)
        if hashlib.sha256(data).hexdigest() != sha:
            raise BlobCorrupted(f"blob {sha[:12]} from {self.address} failed verification")
        return data

    def has(self, shas: list[str]) -> list[bool]:
        return list(self.stub.HasBlob(pb.HasBlobRequest(sha256=shas), timeout=self.timeout).present)

    def manifest(self) -> list[str]:
        """Keys the node holds, verified against the digest on the last chunk."""
        buf, claimed = bytearray(), ""
        for ch in self.stub.GetBlob(pb.GetBlobRequest(sha256=MANIFEST), timeout=self.timeout):
            buf += ch.data
            if ch.last:
                claimed = ch.sha256
        if hashlib.sha256(bytes(buf)).hexdigest() != claimed:
            raise BlobCorrupted(f"manifest from {self.address} failed verification")
        return bytes(buf).decode().split()

    def close(self) -> None:
        self.channel.close()


class BlobService(rpc.BlobStoreServicer):
    def __init__(self, store: BlobStore, peers: list[str]):
        self.store = store
        self.peers = [BlobClient(p, timeout=10.0) for p in peers]
        self.stop = threading.Event()

    # ------------------------------------------------------------------ anti-entropy
    def sync_from_peers(self) -> dict[str, int]:
        """One anti-entropy pass: pull every blob a reachable peer has and this node lacks.
        Returns {pulled, failed, unreachable}."""
        out = {"pulled": 0, "failed": 0, "unreachable": 0}
        for peer in self.peers:
            try:
                keys = peer.manifest()
            except (grpc.RpcError, BlobCorrupted):
                out["unreachable"] += 1
                continue
            for sha in keys:
                if self.stop.is_set():
                    return out
                try:
                    if self.store.has(sha):
                        continue
                    self.store.put(peer.get(sha), expected_sha=sha)  # get() verifies, put() re-verifies
                    out["pulled"] += 1
                except (grpc.RpcError, BlobCorrupted, ValueError) as e:
                    out["failed"] += 1
                    log.warning("anti-entropy: %s from %s failed: %s", sha[:12], peer.address, e)
        return out

    def anti_entropy_loop(self, every_s: float, retry_s: float = 1.0) -> None:
        """Background: sync at start, retrying every `retry_s` until every peer has answered
        once (peers may still be starting), then every `every_s`."""
        wait, synced_all = 0.0, False
        while not self.stop.wait(wait):
            try:
                res = self.sync_from_peers()
            except Exception as e:  # never let the thread die: the next pass retries
                log.warning("anti-entropy pass failed: %s", e)
                res = {"pulled": 0, "failed": 0, "unreachable": len(self.peers)}
            if res["pulled"] or res["failed"]:
                log.info("anti-entropy: %s", res)
            emit.emit("blob", event="anti_entropy", **res)
            synced_all = synced_all or not res["unreachable"]
            wait = every_s if synced_all else retry_s

    # ------------------------------------------------------------------ RPCs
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
        if sha == MANIFEST:
            listing = " ".join(self.store.keys()).encode()
            yield from _chunks(listing, hashlib.sha256(listing).hexdigest())
            return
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


def serve(port: int, root: str, peers: list[str], block: bool = True,
          anti_entropy_s: float = 30.0) -> grpc.Server:
    """Start a blob node. `anti_entropy_s` <= 0 disables the background sync. The returned
    server carries the servicer as `.service`; `service.stop.set()` ends the sync thread."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16), options=GRPC_OPTIONS)
    service = BlobService(BlobStore(root), peers)
    rpc.add_BlobStoreServicer_to_server(service, server)
    server.add_insecure_port(f"0.0.0.0:{port}")
    server.start()
    server.service = service
    log.info("blob node on :%d root=%s peers=%s", port, root, peers)
    threading.Thread(target=_obs_stats_loop, args=(service.stop,), daemon=True, name="blob-obs").start()
    if peers and anti_entropy_s > 0:
        threading.Thread(target=service.anti_entropy_loop, args=(anti_entropy_s,), daemon=True,
                         name="blob-anti-entropy").start()
    if block:
        try:
            server.wait_for_termination()
        finally:
            service.stop.set()
            emit.emit("obs", **emit.stats())
    return server


def _obs_stats_loop(stop: threading.Event, every_s: float = 5.0) -> None:
    """Periodic {sent, dropped} of this process's emitter, so the collector can detect drops."""
    while not stop.wait(every_s):
        emit.emit("obs", **emit.stats())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--peers", nargs="*", default=[])
    ap.add_argument("--anti-entropy-s", type=float, default=30.0, help="sync period; <= 0: off")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    emit.configure(node=f"blob:{a.port}")
    serve(a.port, a.root, a.peers, anti_entropy_s=a.anti_entropy_s)


if __name__ == "__main__":
    main()

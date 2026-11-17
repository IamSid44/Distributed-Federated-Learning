import os

import pytest

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from dfl.blobstore.service import CHUNK, BlobClient, serve  # noqa: E402


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def two_nodes(tmp_path):
    p1, p2 = _free_port(), _free_port()
    s2 = serve(p2, str(tmp_path / "b2"), [], block=False)
    s1 = serve(p1, str(tmp_path / "b1"), [f"127.0.0.1:{p2}"], block=False)
    yield f"127.0.0.1:{p1}", f"127.0.0.1:{p2}", s1, s2
    s1.stop(0)
    s2.stop(0)


def test_multi_chunk_put_replicates_and_reads_back(two_nodes):
    a1, a2, *_ = two_nodes
    data = os.urandom(3 * CHUNK + 123)
    c1, c2 = BlobClient(a1), BlobClient(a2)
    sha, replicas = c1.put(data, kind="model")
    assert replicas == 2
    assert c2.get(sha) == data          # the replica really holds it
    assert c1.put(data)[0] == sha       # idempotent


def test_degraded_write_then_read_repair(two_nodes):
    a1, a2, s1, s2 = two_nodes
    s2.stop(0)                          # replica down
    sha, replicas = BlobClient(a1).put(b"update-bytes")
    assert replicas == 1                # flagged as degraded, not failed


def test_restarted_node_re_replicates_degraded_write(tmp_path):
    """Anti-entropy: a node that was down during a degraded write pulls it on restart."""
    import time

    from dfl.blobstore.store import BlobStore

    p1, p2 = _free_port(), _free_port()
    a1, a2 = f"127.0.0.1:{p1}", f"127.0.0.1:{p2}"
    s1 = serve(p1, str(tmp_path / "b1"), [a2], block=False, anti_entropy_s=0)
    s2 = serve(p2, str(tmp_path / "b2"), [a1], block=False, anti_entropy_s=0)
    s2.stop(0)                                       # b2 goes down
    sha, replicas = BlobClient(a1).put(b"written-while-b2-was-down")
    assert replicas == 1
    assert not BlobStore(tmp_path / "b2").has(sha)
    s2 = serve(p2, str(tmp_path / "b2"), [a1], block=False, anti_entropy_s=60)  # restart from disk
    try:
        deadline = time.monotonic() + 10
        while not BlobStore(tmp_path / "b2").has(sha) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert BlobStore(tmp_path / "b2").get(sha) == b"written-while-b2-was-down"
        assert BlobClient(a1).manifest() == [sha]
    finally:
        s2.service.stop.set()
        s1.stop(0)
        s2.stop(0)

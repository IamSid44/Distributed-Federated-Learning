"""The client's leader failure detector: heartbeats that fail or are refused NOT_LEADER, a configured
number of times in a row, cancel the Subscribe stream so run() finds the new leader. Under a silent
partition the stream itself never errors (WS0 gate, round 14: a client hung on the cut-off leader)."""

import asyncio

import grpc
import pytest

from dfl.client.node import ClientNode
from dfl.proto import fl_pb2 as pb


class Stream:
    def __init__(self):
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


class Stub:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def Heartbeat(self, req, timeout=None):  # noqa: N802
        self.calls += 1
        r = self.replies.pop(0) if self.replies else "ok"
        if r == "timeout":
            raise grpc.aio.AioRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, None, None, "silent partition")
        status = pb.ACCEPTED if r == "ok" else pb.NOT_LEADER
        return pb.HeartbeatReply(ack=pb.Ack(status=status), term=3)


def client(replies, misses=2):
    c = object.__new__(ClientNode)
    c.cid, c.highest_term, c.events = "c0", 3, []
    c.dcfg = {"heartbeat_s": 0.001, "rpc_timeout_s": 0.001, "leader_misses": misses}
    c.stub = Stub(replies)
    c._event = lambda **row: c.events.append(row)
    return c


def run(c, stream, limit_s=1.0):
    async def go():
        try:
            await asyncio.wait_for(c._heartbeats(stream), limit_s)
        except TimeoutError:
            pass
    asyncio.run(go())


@pytest.mark.parametrize("bad", ["timeout", "not_leader"])
def test_consecutive_misses_cancel_the_stream(bad):
    c, s = client([bad, bad]), Stream()
    run(c, s)
    assert s.cancelled and c.leader_suspect and c.stub.calls == 2
    assert c.events == [{"kind": "leader_suspect", "misses": 2}]


def test_an_answered_heartbeat_resets_the_count():
    c, s = client(["timeout", "ok", "timeout", "ok", "timeout", "ok"]), Stream()
    run(c, s, limit_s=0.2)
    assert not s.cancelled and c.stub.calls > 6


def test_zero_disables_the_detector():
    c, s = client(["timeout"] * 50, misses=0), Stream()
    run(c, s, limit_s=0.2)
    assert not s.cancelled

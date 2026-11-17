"""Client-side fencing (B2) and round aborts (B7), driven through ClientNode's internals with a
fake coordinator stub, a fake blob pool and a trainer that blocks until the test releases it."""

import asyncio
import json
import threading

import torch

from dfl.client.node import ClientNode
from dfl.common.serialize import vector_to_bytes
from dfl.interfaces import Shard
from dfl.proto import fl_pb2 as pb

CID = "c000"
H = "ab" * 32


class FakeBlobs:
    def get(self, sha):
        return vector_to_bytes(torch.zeros(4))

    def put(self, data, kind=""):
        return H, 1


class BlockingTrainer:
    """train() waits for `release`; records whether should_stop was raised when it ends."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.stopped = None

    def train(self, model, shard, ctx):
        self.started.set()
        assert self.release.wait(10)
        stop = ctx.extra.get("should_stop")
        self.stopped = bool(stop and stop())
        return torch.ones_like(model), 8, 0.5


class FakeStub:
    """SubmitUpdate answers via `answer(req) -> Status`; `during(req)` runs while the call is out."""

    def __init__(self, answer, during=None):
        self.calls: list[pb.SubmitUpdateRequest] = []
        self.answer, self.during = answer, during

    async def SubmitUpdate(self, req, timeout=None):  # noqa: N802
        c = pb.SubmitUpdateRequest()
        c.CopyFrom(req)
        self.calls.append(c)
        await asyncio.sleep(0)
        if self.during:
            await self.during(c)
        return pb.SubmitAck(ack=pb.Ack(status=self.answer(c)))


def make_node(tmp_path, stub, trainer=None) -> ClientNode:
    n = ClientNode.__new__(ClientNode)
    n.cfg = {"aggregation": {"weighting": "samples"}, "round": {"min_participants": 1},
             "secagg": {"weight_ref": 1.0}}
    n.dcfg = {"rpc_timeout_s": 1.0, "rpc_retries": 0}
    n.index, n.cid, n.seed, n.device = 0, CID, 0, "cpu"
    n.shard = Shard(CID, torch.zeros(8, 4), torch.zeros(8, dtype=torch.long))
    n.trainer = trainer or BlockingTrainer()
    n.slowdown, n.crash_round, n.sa_drop_round, n.dropout_prob = 1.0, None, None, 0.0
    n.blobs = FakeBlobs()
    n.state_path = tmp_path / f"{CID}.json"
    n.events_path = tmp_path / f"{CID}.jsonl"
    n.highest_term = 0
    n.abandon_stale = False
    n.attack, n.attack_start, n.async_mode = None, 0, False
    n._init_round_state()
    n.stub = stub
    return n


def round_start(r, term, cohort=(CID,)):
    return pb.CoordinatorEvent(round_start=pb.RoundStart(
        fence=pb.Fence(term=term, round_id=r), model_hash=H, cohort=list(cohort)))


def aborted(r, term):
    return pb.CoordinatorEvent(round_aborted=pb.RoundAborted(fence=pb.Fence(term=term, round_id=r),
                                                             reason="test"))


def events(node):
    return [json.loads(line) for line in node.events_path.read_text().splitlines()]


async def until(cond, timeout=5.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, "timed out"
        await asyncio.sleep(0.01)


async def drain():
    for _ in range(20):
        await asyncio.sleep(0.01)


def test_round_start_mid_training_refences_submission(tmp_path):
    """(a) Training starts under term 1; a new leader's RoundStart (term 2) arrives meanwhile;
    the one submission goes out under term 2."""
    async def go():
        stub = FakeStub(lambda req: pb.ACCEPTED if req.fence.term == 2 else pb.REJECTED_STALE_TERM)
        node = make_node(tmp_path, stub)
        await node._dispatch(round_start(5, 1))
        await until(node.trainer.started.is_set)
        await node._dispatch(round_start(5, 2))  # busy with round 5: no second training
        assert node.fences[5].term == 2 and not stub.calls
        node.trainer.release.set()
        await until(lambda: stub.calls)
        await drain()
        assert [c.fence.term for c in stub.calls] == [2]
        assert node.unacked == {} and node.highest_term == 2
        assert json.loads(node.state_path.read_text()) == {"highest_term": 2}
        assert [e["status"] for e in events(node) if e["kind"] == "round"] == ["ACCEPTED"]

    asyncio.run(go())


def test_stale_term_with_newer_fence_resubmits_immediately(tmp_path):
    """(b) The leader changes while the call is out: REJECTED_STALE_TERM, but RoundStart(term 2)
    has arrived meanwhile, so the same update is resent at once under term 2."""
    async def go():
        node = None

        async def during(req):
            if req.fence.term == 1:
                await node._dispatch(round_start(5, 2))  # in flight: must not start a second call

        stub = FakeStub(lambda req: pb.ACCEPTED if req.fence.term == 2 else pb.REJECTED_STALE_TERM,
                        during)
        node = make_node(tmp_path, stub)
        node.busy.add(5)
        req = pb.SubmitUpdateRequest(fence=pb.Fence(term=1, round_id=5), client_id=CID, update_hash=H)
        status = await node._submit(req)
        await drain()
        assert status == "ACCEPTED"
        assert [c.fence.term for c in stub.calls] == [1, 2]
        assert {c.update_hash for c in stub.calls} == {H}
        assert node.unacked == {} and not node.inflight
        assert any(e["kind"] == "refence" and e["new_term"] == 2 for e in events(node))

    asyncio.run(go())


def test_stale_term_without_newer_fence_waits_for_round_start(tmp_path):
    """(b') No newer fence known: the update waits in unacked; a reconnect alone does not resend
    it; the next RoundStart for the round does, under its fence."""
    async def go():
        stub = FakeStub(lambda req: pb.ACCEPTED if req.fence.term == 2 else pb.REJECTED_STALE_TERM)
        node = make_node(tmp_path, stub)
        node.busy.add(5)
        req = pb.SubmitUpdateRequest(fence=pb.Fence(term=1, round_id=5), client_id=CID, update_hash=H)
        assert await node._submit(req) == "REJECTED_STALE_TERM"
        assert 5 in node.unacked and len(stub.calls) == 1
        node._resubmit_refenced()  # reconnect: nothing newer known, nothing sent
        await drain()
        assert len(stub.calls) == 1
        await node._dispatch(round_start(5, 2))
        await until(lambda: len(stub.calls) == 2)
        await drain()
        assert stub.calls[1].fence.term == 2 and stub.calls[1].update_hash == H
        assert node.unacked == {}

    asyncio.run(go())


def test_reconnect_resubmits_when_newer_fence_known(tmp_path):
    async def go():
        stub = FakeStub(lambda req: pb.ACCEPTED if req.fence.term == 3 else pb.NOT_LEADER)
        node = make_node(tmp_path, stub)
        node.busy.add(7)
        req = pb.SubmitUpdateRequest(fence=pb.Fence(term=1, round_id=7), client_id=CID, update_hash=H)
        assert await node._submit(req) == "NOT_LEADER"
        node._note_fence(pb.Fence(term=3, round_id=7))
        node._resubmit_refenced()
        await until(lambda: len(stub.calls) == 2)
        await drain()
        assert stub.calls[1].fence.term == 3 and node.unacked == {}

    asyncio.run(go())


def test_never_submits_a_different_update_for_a_round(tmp_path):
    async def go():
        stub = FakeStub(lambda req: pb.ACCEPTED)
        node = make_node(tmp_path, stub)
        f = pb.Fence(term=1, round_id=2)
        assert await node._submit(pb.SubmitUpdateRequest(fence=f, client_id=CID, update_hash=H)) == "ACCEPTED"
        other = pb.SubmitUpdateRequest(fence=f, client_id=CID, update_hash="cd" * 32)
        assert await node._submit(other) == "refused_different_update"
        assert len(stub.calls) == 1

    asyncio.run(go())


def test_round_aborted_clears_state_and_cancels_training(tmp_path):
    """(c) RoundAborted mid-training: the trainer is told to stop, nothing is submitted, the
    round's unacked entry and SecAgg state are dropped, and later events for it are ignored."""
    async def go():
        stub = FakeStub(lambda req: pb.ACCEPTED)
        node = make_node(tmp_path, stub)
        await node._dispatch(round_start(4, 1))
        await until(node.trainer.started.is_set)
        # pretend an earlier submission for round 4 is unacked and SecAgg state exists
        node.unacked[4] = pb.SubmitUpdateRequest(fence=pb.Fence(term=1, round_id=4), update_hash=H)
        fut = asyncio.get_running_loop().create_future()
        node.sa_trained[4], node.sa[4], node.sa_meta[4] = fut, object(), (16, 3)
        await node._dispatch(aborted(4, 1))
        assert 4 in node.aborted and 4 not in node.unacked and 4 not in node.fences
        assert fut.cancelled() and 4 not in node.sa and 4 not in node.sa_meta
        node.trainer.release.set()
        await until(lambda: any(e.get("status") == "abandoned_aborted" for e in events(node)))
        assert node.trainer.stopped is True
        await node._dispatch(round_start(4, 2))  # a re-announcement must not resurrect it
        await drain()
        assert stub.calls == [] and node.unacked == {}
        assert await node._submit(pb.SubmitUpdateRequest(fence=pb.Fence(term=2, round_id=4),
                                                         update_hash=H)) == "aborted"
        assert stub.calls == []
        assert any(e["kind"] == "round_aborted" and e["dropped_unacked"] for e in events(node))

    asyncio.run(go())


def test_round_aborted_while_submit_in_flight_is_forgotten(tmp_path):
    async def go():
        node = None

        async def during(req):
            await node._dispatch(aborted(3, 1))

        stub = FakeStub(lambda req: pb.REJECTED_STALE_TERM, during)
        node = make_node(tmp_path, stub)
        node._note_fence(pb.Fence(term=1, round_id=3))
        req = pb.SubmitUpdateRequest(fence=pb.Fence(term=1, round_id=3), client_id=CID, update_hash=H)
        await node._submit(req)
        assert node.unacked == {} and len(stub.calls) == 1

    asyncio.run(go())


def test_highest_term_persisted(tmp_path):
    node = make_node(tmp_path, FakeStub(lambda req: pb.ACCEPTED))
    for t in [1, 2, 2, 5]:
        assert node._see_term(t)
    assert not node._see_term(4)
    assert json.loads(node.state_path.read_text()) == {"highest_term": 5}
    assert not node.state_path.with_suffix(".tmp").exists()

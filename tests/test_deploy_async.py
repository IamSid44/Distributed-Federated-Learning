"""Async FedBuff in deployment: the leader's submit path (buffer full, base round) and the
server-side staleness discount, plus the client's async loop, without processes or sockets."""

import asyncio
import hashlib
import time

import pytest
import torch

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from test_client_fencing import FakeStub, make_node, round_start  # noqa: E402
from test_failover_fixes import make_coord, open_round, submit  # noqa: E402

from dfl.common.serialize import bytes_to_vector, vector_to_bytes  # noqa: E402
from dfl.coordinator import server as srv  # noqa: E402
from dfl.coordinator.log import CommandRejected, LocalLog  # noqa: E402
from dfl.coordinator.state import Phase  # noqa: E402
from dfl.emulation.fedbuff import staleness_discount  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402

ASYNC = ("async.enabled=true", "async.buffer=1", "async.staleness_exponent=0.5")


async def _round(c, cid="c0", vec=None, base_round=0, cohort=("c0", "c1")):
    """One async round through the real submit and close path; returns (round, accept status)."""
    r = await open_round(c, cohort=cohort)
    c.track = srv.RoundTrack(r.round_id, time.monotonic())
    req = submit(c, cid, sha=hashlib.sha256(f"{cid}-{r.round_id}".encode()).hexdigest(), round_id=r.round_id)
    req.base_round = base_round
    c.blobs.d[req.update_hash] = vector_to_bytes(torch.ones(4) if vec is None else vec)
    status = (await c._submit(req)).ack.status
    return r, status


def test_buffer_full_is_late_and_closes_the_round(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog, ASYNC)
        r, status = await _round(c)
        assert status == pb.ACCEPTED and c.track.all_in.is_set()  # buffer of 1: collection may close
        late = submit(c, "c1", round_id=r.round_id)
        c.blobs.d[late.update_hash] = vector_to_bytes(torch.ones(4))
        reply = await c._submit(late)
        assert reply.ack.status == pb.REJECTED_LATE and "buffer full" in reply.ack.detail
        assert set(r.accepted) == {"c0"} and "c1@0" in c.track.late
        rlog.close()

    asyncio.run(go())


def test_base_round_after_the_open_round_is_a_conflict(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog, (*ASYNC, "async.buffer=2"))
        r = await open_round(c)
        c.track = srv.RoundTrack(r.round_id, time.monotonic())
        req = submit(c, "c0", round_id=r.round_id)
        req.base_round = 5  # a model this leader has not published yet
        c.blobs.d[req.update_hash] = vector_to_bytes(torch.ones(4))
        reply = await c._submit(req)
        assert reply.ack.status == pb.REJECTED_CONFLICT and "base round" in reply.ack.detail
        assert not r.accepted
        # The state machine refuses it too, whatever a faulty leader proposes.
        with pytest.raises(CommandRejected):
            await rlog.propose(pb.RoundCommand(accept=pb.UpdateAccepted(
                round_id=r.round_id, client_id="c0", update_hash=req.update_hash, n_samples=10,
                weight=10.0, base_round=3)))
        rlog.close()

    asyncio.run(go())


def test_leader_applies_the_staleness_discount_from_the_logged_base_round(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog, ASYNC)
        model = torch.zeros(4)
        base, _ = c.blobs.put(vector_to_bytes(model))
        for _ in range(2):  # rounds 0 and 1 commit fresh updates (tau = 0: no discount)
            r, status = await _round(c, base_round=rlog.sm.next_round_id)
            assert status == pb.ACCEPTED
            model, base = await c._close_round(r, model, base, T=0.0, allow_extension=False)
            assert r.phase == Phase.COMMITTED
        assert torch.allclose(model, torch.full((4,), 2.0))
        # Round 2: an update trained on round 0's model; rounds 0 and 1 committed since: tau = 2.
        r, status = await _round(c, base_round=0)
        assert status == pb.ACCEPTED and r.accepted["c0"].base_round == 0
        assert r.staleness(0, rlog.sm.rounds) == 2
        new, _ = await c._close_round(r, model, base, T=0.0, allow_extension=False)
        s = staleness_discount(2, 0.5)
        assert torch.allclose(new, model + s * torch.ones(4))
        assert c.run.rows[-1]["staleness_max"] == 2
        # The logged aggregate is the discounted one, so a new leader's recompute agrees (B5).
        assert torch.allclose(bytes_to_vector(c.blobs.get(r.result_hash)), s * torch.ones(4))
        again = await c._plain_inputs(dict(r.accepted), r)
        assert torch.allclose(again[0].vector, s * torch.ones(4))
        rlog.close()

    asyncio.run(go())


# ---------------------------------------------------------------- client
class QuickTrainer:
    def __init__(self):
        self.calls = []

    def train(self, model, shard, ctx):
        self.calls.append(ctx.round_id)
        return torch.ones_like(model), 8, 0.5


def test_client_async_loop_moves_late_update_on_and_waits_for_a_newer_round(tmp_path):
    async def go():
        answers = {0: pb.REJECTED_LATE, 1: pb.ACCEPTED, 2: pb.ACCEPTED}
        stub = FakeStub(lambda req: answers[req.fence.round_id])
        trainer = QuickTrainer()
        n = make_node(tmp_path, stub, trainer)
        n.async_mode = True
        await n._dispatch(round_start(0, 1))
        for _ in range(50):
            await asyncio.sleep(0.01)
            if stub.calls:
                break
        await asyncio.sleep(0.05)
        assert [(c.fence.round_id, c.base_round) for c in stub.calls] == [(0, 0)]  # late, waiting
        await n._dispatch(round_start(1, 1))
        await asyncio.sleep(0.1)
        # The same update (same blob) goes to round 1, still tagged with base round 0.
        assert [(c.fence.round_id, c.base_round) for c in stub.calls] == [(0, 0), (1, 0)]
        assert stub.calls[0].update_hash == stub.calls[1].update_hash
        assert trainer.calls == [0]  # accepted in round 1: no retraining until a newer round
        await n._dispatch(round_start(2, 1))
        await asyncio.sleep(0.1)
        assert trainer.calls == [0, 2] and (stub.calls[-1].fence.round_id, stub.calls[-1].base_round) == (2, 2)
        assert n._async_task is not None and not n._async_task.done()
        n._async_task.cancel()

    asyncio.run(go())


def test_client_async_loop_survives_a_failed_step(tmp_path):
    async def go():
        stub = FakeStub(lambda req: pb.ACCEPTED)

        class Flaky(QuickTrainer):
            def train(self, model, shard, ctx):
                super().train(model, shard, ctx)
                if len(self.calls) == 1:
                    raise RuntimeError("boom")
                return torch.ones_like(model), 8, 0.5

        n = make_node(tmp_path, stub, Flaky())
        n.async_mode = True
        await n._dispatch(round_start(0, 1))
        await asyncio.sleep(0.6)
        assert not n._async_task.done() and not stub.calls  # recorded, still alive
        await n._dispatch(round_start(1, 1))
        await asyncio.sleep(0.1)
        assert [c.fence.round_id for c in stub.calls] == [1]
        n._async_task.cancel()

    asyncio.run(go())


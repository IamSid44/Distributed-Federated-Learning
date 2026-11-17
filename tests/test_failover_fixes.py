"""One test per coordinator/Raft fix (B1, B3-B6) and for consensus-backed failpoints.

The Coordinator is built without its dataset and trainer (Coordinator.__new__ plus the
attributes the code paths under test read), over a LocalLog and an in-memory blob pool."""

import asyncio
import hashlib
import json
import random
import time

import pytest
import torch

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from dfl.blobstore.pool import BlobUnavailable  # noqa: E402
from dfl.common.serialize import bytes_to_vector, vector_to_bytes  # noqa: E402
from dfl.config import config_hash, load_config  # noqa: E402
from dfl.coordinator import server as srv  # noqa: E402
from dfl.coordinator.log import CommandRejected, LocalLog, NotLeader  # noqa: E402
from dfl.coordinator.state import Phase, RoundStateMachine  # noqa: E402
from dfl.core.round_policy import DeadlinePolicy, round_arrivals  # noqa: E402
from dfl.plugins.aggregators import build_aggregator  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402
from dfl.raft.core import AppendReply, RaftConfig, RaftCore, Role, Storage, VoteReply  # noqa: E402

H = "a" * 64


class MemBlobs:
    def __init__(self):
        self.d: dict[str, bytes] = {}

    def put(self, data: bytes, kind: str = ""):
        sha = hashlib.sha256(data).hexdigest()
        self.d[sha] = data
        return sha, 2

    def get(self, sha: str) -> bytes:
        if sha not in self.d:
            raise BlobUnavailable(sha)
        return self.d[sha]

    def has(self, sha: str) -> bool:
        return sha in self.d


class MemRun:
    def __init__(self):
        self.rows = []

    def log(self, row):
        self.rows.append(dict(row))


class Sink:
    def __init__(self):
        self.lines = []

    def write(self, s):
        self.lines.append(s)

    def flush(self):
        pass

    def events(self):
        return [json.loads(x)["event"] for x in self.lines]


def make_coord(rlog, overrides=(), failpoints=()):
    cfg = load_config(None, ["eval.every=1000", "rounds=1000", "round.min_participants=1", *overrides])
    c = srv.Coordinator.__new__(srv.Coordinator)
    c.cfg, c.dcfg, c.rlog, c.run, c.node_id = cfg, cfg["deploy"], rlog, MemRun(), "r0"
    c.cfg_hash, c.seed, c.k, c.target = config_hash(cfg), 0, 1, 1000
    c.clients, c.blobs, c.submit_lock, c.track = {}, MemBlobs(), asyncio.Lock(), None
    c.policy = DeadlinePolicy(cfg["round"]["deadline"])
    c.aggregator = build_aggregator(cfg["aggregation"])
    c.joined = asyncio.Event()
    c.audit, c.events = Sink(), Sink()
    c.submit_counts, c.failpoints = {}, set(failpoints)
    c.t_start, c.cum_bytes, c.attempts = time.monotonic(), 0, 0
    c.ready_term = rlog.term
    c.lead_started = time.monotonic()
    c.async_mode, c.buffer = bool(cfg["async"]["enabled"]), int(cfg["async"]["buffer"])
    c.x_test = c.y_test = c.asr_set = None
    return c


def submit(c, cid="c0", sha=None, n=10, w=None, round_id=0):
    sha = sha or hashlib.sha256(cid.encode()).hexdigest()
    return pb.SubmitUpdateRequest(fence=pb.Fence(term=c.rlog.term, round_id=round_id), client_id=cid,
                                  update_hash=sha, n_samples=n, weight=float(n if w is None else w))


async def open_round(c, cohort=("c0", "c1"), deadline_s=60.0, opened_ms=None):
    opened = opened_ms if opened_ms is not None else int(time.time() * 1000)
    await c.rlog.propose(pb.RoundCommand(open=pb.OpenRound(
        round_id=c.sm.next_round_id, base_model_hash=c.sm.model_hash or H, cohort=list(cohort),
        deadline_unix_ms=opened + int(deadline_s * 1000), opened_unix_ms=opened)))
    return c.sm.open_round()


# ---------------------------------------------------------------- B1
def test_b1_rejected_command_raises_and_is_never_acked(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        with pytest.raises(CommandRejected):  # nothing open
            await rlog.propose(pb.RoundCommand(aborted=pb.Aborted(round_id=7, reason="x")))
        c = make_coord(rlog)
        r = await open_round(c)
        c.track = srv.RoundTrack(r.round_id, time.monotonic())
        req = submit(c, n=0)  # leader-side weight check passes (0 == 0); the state machine refuses
        c.blobs.d[req.update_hash] = b"u"
        reply = await c._submit(req)
        assert reply.ack.status != pb.ACCEPTED and "non-positive" in reply.ack.detail
        assert not r.accepted
        rlog.close()

    asyncio.run(go())


# ---------------------------------------------------------------- B3
def test_b3_raft_core_ready_only_after_noop_commits_and_applies():
    st = {i: Storage() for i in ("a", "b", "c")}
    a = RaftCore("a", list(st), st["a"], random.Random(0), RaftConfig())
    a.tick(0)
    a.tick(10_000)  # election timeout: candidate
    assert a.role == Role.CANDIDATE
    a.receive(10_001, "b", VoteReply(a.term, True))
    assert a.role == Role.LEADER and a.noop_index == 1
    assert not a.ready()  # no-op not replicated to a majority yet
    a.receive(10_002, "b", AppendReply(a.term, True, match_index=1))
    assert a.commit_index == 1 and not a.ready()  # committed but not yet handed to the applier
    a.take_committed()
    assert a.ready()


def test_b3_lead_waits_for_ready_before_driving(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        gate = asyncio.Event()
        order = []

        async def wait_ready():
            order.append("wait")
            await gate.wait()
            order.append("ready")

        rlog.wait_ready = wait_ready
        c = make_coord(rlog)
        c.ready_term = -1

        async def drive():
            order.append("drive")
            assert c.serving
            c.target = 0  # stop the loop

        c._drive = drive
        c._finish = lambda: asyncio.sleep(0)
        task = asyncio.create_task(c.lead())
        await asyncio.sleep(0.05)
        assert order == ["wait"] and not c.serving
        reply = await c._submit(submit(c))
        assert reply.ack.status == pb.NOT_LEADER  # not serving until caught up
        gate.set()
        await asyncio.wait_for(task, 2)
        assert order == ["wait", "ready", "drive"]
        rlog.close()

    asyncio.run(go())


# ---------------------------------------------------------------- B4
def test_b4_submit_after_close_is_late_and_aggregate_uses_snapshot(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog)
        r = await open_round(c)
        c.track = srv.RoundTrack(r.round_id, time.monotonic())
        req = submit(c, "c0")
        c.blobs.d[req.update_hash] = vector_to_bytes(torch.ones(4))
        assert (await c._submit(req)).ack.status == pb.ACCEPTED
        c.track.closed = True  # what _close_round sets under submit_lock
        late = submit(c, "c1")
        c.blobs.d[late.update_hash] = vector_to_bytes(torch.ones(4))
        reply = await c._submit(late)
        assert reply.ack.status == pb.REJECTED_LATE and set(r.accepted) == {"c0"}
        # A snapshot that no longer matches the log is never aggregated.
        stale = {}
        model = torch.zeros(4)
        await c._aggregate_and_commit(r, [], stale, model, H, {"round_id": 0, "cohort": 2})
        assert r.phase == Phase.ABORTED and "changed" in r.abort_reason
        rlog.close()

    asyncio.run(go())


# ---------------------------------------------------------------- B5
async def _aggregated_round(c, delta_logged, delta_client):
    model = torch.zeros(4)
    base, _ = c.blobs.put(vector_to_bytes(model))
    await c.rlog.propose(pb.RoundCommand(open=pb.OpenRound(
        round_id=0, base_model_hash=base, cohort=["c0"], deadline_unix_ms=1)))
    upd, _ = c.blobs.put(vector_to_bytes(delta_client))
    await c.rlog.propose(pb.RoundCommand(accept=pb.UpdateAccepted(
        round_id=0, client_id="c0", update_hash=upd, n_samples=1, weight=1.0)))
    logged = hashlib.sha256(vector_to_bytes(delta_logged)).hexdigest()
    r = c.sm.rounds[0]
    await c.rlog.propose(pb.RoundCommand(aggregated=pb.Aggregated(
        round_id=0, result_hash=logged, accepted_set_hash=r.accepted_set_digest())))
    return r, model, base, logged


def test_b5_resume_aggregated_uses_logged_blob_on_mismatch(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog)
        logged_delta = torch.full((4,), 0.5)
        r, model, base, logged = await _aggregated_round(c, logged_delta, torch.ones(4))
        c.blobs.put(vector_to_bytes(logged_delta))  # the logged aggregate blob survives
        new, new_hash = await c._resume(r, model, base)  # must not raise
        assert r.phase == Phase.COMMITTED
        assert torch.equal(new, model + logged_delta)  # base + lr * logged, not the recompute
        assert torch.equal(bytes_to_vector(c.blobs.get(new_hash)), new)
        assert "recompute_mismatch" in c.events.events()
        rlog.close()

    asyncio.run(go())


def test_b5_resume_aggregated_aborts_if_blob_missing_and_recompute_differs(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog)
        r, model, base, logged = await _aggregated_round(c, torch.full((4,), 0.5), torch.ones(4))
        await c._resume(r, model, base)
        assert r.phase == Phase.ABORTED and "missing" in r.abort_reason
        rlog.close()

    asyncio.run(go())


def test_b5_resume_aggregated_restores_missing_blob_when_recompute_matches(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog)
        delta = torch.ones(4)
        agg = c._aggregate(type("R", (), {"round_id": 0})(), [srv.WeightedInput("c0", delta, 1.0)],
                           torch.zeros(4))
        r, model, base, logged = await _aggregated_round(c, agg, delta)
        await c._resume(r, model, base)
        assert r.phase == Phase.COMMITTED and c.blobs.has(logged)
        assert "recompute_mismatch" not in c.events.events()
        rlog.close()

    asyncio.run(go())


# ---------------------------------------------------------------- B6
def test_b6_rebuild_reproduces_adaptive_deadline(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog, ["round.deadline.policy=adaptive", "round.deadline.min_s=1.0",
                              "round.deadline.mult=2.0", "round.deadline.window=3"])
        live = DeadlinePolicy(c.cfg["round"]["deadline"])
        rnd = random.Random(1)
        for rid in range(5):
            opened = 1_000_000 * (rid + 1)
            r = await open_round(c, cohort=("c0", "c1", "c2"), opened_ms=opened)
            for cid in ("c0", "c1", "c2")[: 1 + rid % 3]:
                await rlog.propose(pb.RoundCommand(accept=pb.UpdateAccepted(
                    round_id=r.round_id, client_id=cid, update_hash=H, n_samples=1, weight=1.0,
                    arrival_ms=opened + rnd.randint(500, 9000))))
            live.observe(round_arrivals(r))  # what the leader does at the deadline
            await rlog.propose(pb.RoundCommand(aborted=pb.Aborted(round_id=r.round_id, reason="t")))
        rlog.close()
        # A new leader (here: a restarted one) rebuilds the history from the log alone.
        again = LocalLog(tmp_path)
        p = DeadlinePolicy(c.cfg["round"]["deadline"])
        p.rebuild(again.sm)
        assert list(p.history) == list(live.history) and p.deadline() == live.deadline()
        assert p.deadline() != DeadlinePolicy(c.cfg["round"]["deadline"]).deadline()
        again.close()

    asyncio.run(go())


# ---------------------------------------------------------------- failpoints
class Exited(Exception):
    pass


def test_failpoint_fires_exactly_once_across_restart(tmp_path, monkeypatch):
    def fake_exit(code):
        raise Exited(code)

    monkeypatch.setattr(srv.os, "_exit", fake_exit)

    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog, failpoints=[(1, "collecting")])
        await c._failpoint(0, "collecting")  # not armed for round 0
        with pytest.raises(Exited):
            await c._failpoint(1, "collecting")
        assert (1, "collecting") in rlog.sm.fired
        rlog.close()

        again = LocalLog(tmp_path)  # the restarted (or next) leader replays the ChaosMark
        assert (1, "collecting") in again.sm.fired
        assert RoundStateMachine.restore(again.sm.snapshot()).fired == again.sm.fired
        c2 = make_coord(again, failpoints=[(1, "collecting")])
        await c2._failpoint(1, "collecting")  # returns: already fired
        assert c2.events.events() == ["phase"]  # the phase is announced, nothing fires
        # A second ChaosMark for the same point is a rejected no-op.
        with pytest.raises(CommandRejected):
            await again.propose(pb.RoundCommand(chaos=pb.ChaosMark(round_id=1, point="collecting")))
        again.close()

    asyncio.run(go())


def test_failpoint_not_fired_without_leadership(tmp_path, monkeypatch):
    monkeypatch.setattr(srv.os, "_exit", lambda code: (_ for _ in ()).throw(Exited(code)))

    async def go():
        rlog = LocalLog(tmp_path)

        async def not_leader(cmd):
            raise NotLeader("elsewhere")

        rlog.propose = not_leader
        c = make_coord(rlog, failpoints=[(2, "after_open")])
        await c._failpoint(2, "after_open")  # no exit
        assert (2, "after_open") not in rlog.sm.fired and "failpoint_skipped" in c.events.events()
        rlog.close()

    asyncio.run(go())

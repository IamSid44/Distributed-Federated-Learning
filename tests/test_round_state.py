import asyncio

import pytest

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from dfl.coordinator.log import LocalLog  # noqa: E402
from dfl.coordinator.state import Phase, RoundStateMachine, accepted_set_hash  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402

H = "a" * 64


def cmd(**kw) -> pb.RoundCommand:
    return pb.RoundCommand(**kw)


def open_round(sm, r=0, cohort=("c0", "c1", "c2")):
    return sm.apply(sm.applied_index + 1, cmd(open=pb.OpenRound(
        round_id=r, base_model_hash=sm.model_hash or H, cohort=list(cohort), deadline_unix_ms=1)))


def accept(sm, r, c, h="b" * 64, n=10):
    return sm.apply(sm.applied_index + 1, cmd(accept=pb.UpdateAccepted(
        round_id=r, client_id=c, update_hash=h, n_samples=n, weight=float(n))))


def test_update_counted_at_most_once_per_round():
    sm = RoundStateMachine()
    open_round(sm)
    assert accept(sm, 0, "c0")
    assert not accept(sm, 0, "c0")                 # duplicate
    assert not accept(sm, 0, "c0", h="c" * 64)     # conflicting second update
    assert not accept(sm, 0, "zz")                 # not in cohort
    assert len(sm.rounds[0].accepted) == 1


def test_accept_refused_after_round_closes_and_for_other_rounds():
    sm = RoundStateMachine()
    open_round(sm)
    accept(sm, 0, "c0")
    r = sm.rounds[0]
    assert sm.apply(sm.applied_index + 1, cmd(aggregated=pb.Aggregated(
        round_id=0, result_hash="d" * 64, accepted_set_hash=r.accepted_set_digest())))
    assert not accept(sm, 0, "c1")                 # late: phase is AGGREGATED
    assert sm.apply(sm.applied_index + 1, cmd(committed=pb.Committed(
        round_id=0, model_hash="e" * 64, accepted_count=1)))
    assert sm.model_hash == "e" * 64 and sm.current is None and sm.committed_rounds == 1
    assert not accept(sm, 0, "c1")                 # closed
    open_round(sm, r=1)
    assert not accept(sm, 0, "c2")                 # stale round id while round 1 is open


def test_aggregated_must_match_logged_accepted_set():
    sm = RoundStateMachine()
    open_round(sm)
    accept(sm, 0, "c0")
    bogus = accepted_set_hash(0, {})
    assert not sm.apply(sm.applied_index + 1, cmd(aggregated=pb.Aggregated(
        round_id=0, result_hash="d" * 64, accepted_set_hash=bogus)))
    assert sm.rounds[0].phase == Phase.COLLECTING


def test_snapshot_roundtrip():
    sm = RoundStateMachine()
    open_round(sm)
    accept(sm, 0, "c0")
    again = RoundStateMachine.restore(sm.snapshot())
    assert again.snapshot() == sm.snapshot()


def _secagg_round(sm, members=("c0", "c1", "c2", "c3"), t=3):
    return sm.apply(sm.applied_index + 1, cmd(open=pb.OpenRound(
        round_id=sm.next_round_id, base_model_hash=sm.model_hash or H, cohort=list(members),
        deadline_unix_ms=1, secagg=True, groups=[pb.Group(group_id=0, members=list(members), threshold=t)])))


def _keys(sm, holders, r=0):
    return sm.apply(sm.applied_index + 1, cmd(keys=pb.KeysCommitted(
        round_id=r, group_id=0, key_holders=list(holders), roster_hash="f" * 64)))


def _survivors(sm, S, D, r=0):
    return sm.apply(sm.applied_index + 1, cmd(survivors=pb.SurvivorsCommitted(
        round_id=r, group_id=0, survivors=list(S), dropouts=list(D))))


def test_secagg_accepts_only_key_holders_and_only_before_survivors_commit():
    sm = RoundStateMachine()
    _secagg_round(sm)
    assert not accept(sm, 0, "c0")                       # KEYS phase: nothing accepted yet
    assert _keys(sm, ["c0", "c1", "c2"])                 # c3 never shared keys
    assert sm.rounds[0].phase == Phase.COLLECTING
    assert not accept(sm, 0, "c3")                       # not in U2: its input could not unmask
    assert accept(sm, 0, "c0") and accept(sm, 0, "c1")
    assert _survivors(sm, ["c0", "c1"], ["c2"])
    assert sm.rounds[0].phase == Phase.SURVIVORS
    assert not accept(sm, 0, "c2")                       # S and D are fixed: too late for c2


def test_survivor_sets_must_partition_u2_and_cannot_change():
    sm = RoundStateMachine()
    _secagg_round(sm)
    _keys(sm, ["c0", "c1", "c2"])
    accept(sm, 0, "c0")
    accept(sm, 0, "c1")
    assert not _survivors(sm, ["c0", "c1", "c2"], [])    # c2 has no accepted input
    assert not _survivors(sm, ["c0"], ["c2"])            # c1 missing from both sets
    assert not _survivors(sm, ["c0", "c1"], ["c1", "c2"])  # overlap
    assert _survivors(sm, ["c0", "c1"], ["c2"])
    # A second leader cannot re-commit different sets to unlock other shares (C7 by consensus).
    assert not _survivors(sm, ["c0"], ["c1", "c2"])
    assert sm.rounds[0].groups[0]["survivors"] == ["c0", "c1"]
    again = RoundStateMachine.restore(sm.snapshot())
    assert again.snapshot() == sm.snapshot()


def test_local_log_replays_after_restart_and_bumps_term(tmp_path):
    async def go():
        log1 = LocalLog(tmp_path)
        await log1.propose(cmd(open=pb.OpenRound(round_id=0, base_model_hash=H, cohort=["c0"])))
        await log1.propose(cmd(accept=pb.UpdateAccepted(round_id=0, client_id="c0", update_hash=H,
                                                        n_samples=1, weight=1.0)))
        log1.close()
        log2 = LocalLog(tmp_path)  # "restart"
        assert log2.term == log1.term + 1
        assert log2.sm.snapshot() == log1.sm.snapshot()
        log2.close()

    asyncio.run(go())

"""Each checker must flag the violation it exists for. The views below are minimal stand-ins
for a run directory, so the tests need no deployment."""

from types import SimpleNamespace

import pytest

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from dfl.checkers import post  # noqa: E402
from dfl.coordinator.state import RoundStateMachine  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402

H = "a" * 64


def committed_sm(accepted=("c0", "c1", "c2"), secagg=False):
    sm = RoundStateMachine()
    i = 0

    def ap(**kw):
        nonlocal i
        i += 1
        assert sm.apply(i, pb.RoundCommand(**kw)), kw

    ap(open=pb.OpenRound(round_id=0, base_model_hash=H, cohort=list(accepted), deadline_unix_ms=10_000))
    for c in accepted:
        ap(accept=pb.UpdateAccepted(round_id=0, client_id=c, update_hash=H, n_samples=1, weight=1.0))
    ap(aggregated=pb.Aggregated(round_id=0, result_hash=H, accepted_set_hash=sm.rounds[0].accepted_set_digest()))
    ap(committed=pb.Committed(round_id=0, model_hash="b" * 64, accepted_count=len(accepted)))
    return sm


def view(**kw):
    base = dict(events=[], audit=[], client_events=[], sm=committed_sm(), index_of={},
                cfg={"round": {"min_participants": 3}}, logs={}, committed=[])
    base.update(kw)
    return SimpleNamespace(**base)


def audit(c, status="ACCEPTED", t=1.0, fence_term=1, term=1, r=0):
    return {"round_id": r, "client_id": c, "status": status, "t": t, "fence_term": fence_term, "term": term}


def test_c1_flags_two_leaders_in_one_term():
    ok = [{"event": "became_leader", "term": 1, "node": "r0"}, {"event": "became_leader", "term": 2, "node": "r1"}]
    assert post.c1(view(events=ok))[0] == post.PASS
    bad = ok + [{"event": "became_leader", "term": 2, "node": "r2"}]
    assert post.c1(view(events=bad))[0] == post.FAIL


def test_c2_flags_double_counting():
    once = [audit("c0"), audit("c1"), audit("c2"), audit("c0", status="DUPLICATE")]
    assert post.c2(view(audit=once))[0] == post.PASS
    assert post.c2(view(audit=once + [audit("c0")]))[0] == post.FAIL


def test_c5_flags_late_or_stale_acceptance():
    assert post.c5(view(audit=[audit("c0", t=5.0)]))[0] == post.PASS            # 5 s < 10 s deadline
    assert post.c5(view(audit=[audit("c0", t=11.0)]))[0] == post.FAIL           # after the deadline
    assert post.c5(view(audit=[audit("c0", fence_term=1, term=2)]))[0] == post.FAIL


def test_c6_flags_commit_below_k():
    assert post.c6(view())[0] == post.PASS
    assert post.c6(view(sm=committed_sm(accepted=("c0", "c1"))))[0] == post.FAIL


def test_c7_flags_both_share_types_for_one_peer():
    sm = RoundStateMachine()
    sm.rounds[0] = committed_sm().rounds[0]
    sm.rounds[0].secagg = True
    fine = [{"kind": "reveal", "client_id": "c0", "round_id": 0, "b": ["c0", "c1"], "s": ["c2"]},
            {"kind": "reveal", "client_id": "c0", "round_id": 0, "b": ["c0", "c1"], "s": ["c2"]}]  # re-ask
    assert post.c7(view(sm=sm, client_events=fine))[0] == post.PASS
    leak = fine + [{"kind": "reveal", "client_id": "c0", "round_id": 0, "b": ["c2"], "s": []}]
    assert post.c7(view(sm=sm, client_events=leak))[0] == post.FAIL


def test_c9_flags_unmask_before_survivors_commit():
    idx = {(0, "survivors", 0): 7}
    ok = [{"event": "unmask_request_sent", "round_id": 0, "group": 0, "applied_index": 7}]
    early = [{"event": "unmask_request_sent", "round_id": 0, "group": 0, "applied_index": 6}]
    assert post.c9(view(events=ok, index_of=idx))[0] == post.PASS
    assert post.c9(view(events=early, index_of=idx))[0] == post.FAIL


def test_c10_flags_nondeterminism():
    cfg = {"seed": 0, "rounds": 3}
    same = [SimpleNamespace(cfg=cfg, meta={"final_model_sha256": "x"}) for _ in range(2)]
    assert post.c10(same)[0] == post.PASS
    diff = same + [SimpleNamespace(cfg=cfg, meta={"final_model_sha256": "y"})]
    assert post.c10(diff)[0] == post.FAIL

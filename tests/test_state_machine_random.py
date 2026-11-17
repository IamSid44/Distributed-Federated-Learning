"""Randomised command sequences against the round state machine (workflow section 6).

A Hypothesis RuleBasedStateMachine throws valid, invalid and adversarial commands (duplicate
accepts, accepts after close, wrong digests, survivor sets that do not partition U2, repeated
ChaosMarks, bogus round ids) at the machine and checks after every step:

  * at most one accepted update per (round, client); nothing accepted after a round closed;
  * at most one open round, rounds are numbered contiguously, closed rounds never change again;
  * phases only move forward; committed rounds counted and the model hash follows the last commit;
  * a leader that honours the minimum-participants policy K never commits a round below K
    (the state machine itself does not know K: the leader proposes, the checker C6 verifies);
  * SecAgg: survivors are accepted clients, S and D partition U2 (the key holders);
  * a ChaosMark never changes round state;
  * snapshot -> restore -> continue is indistinguishable from never snapshotting;
  * replaying the same command log on a fresh machine gives an identical state (determinism).
"""

import json

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from dfl.coordinator.state import Phase, RoundStateMachine  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402

H = "a" * 64
K = 2
CLIENTS = [f"c{i}" for i in range(5)]
ORDER = {Phase.KEYS: 0, Phase.COLLECTING: 1, Phase.SURVIVORS: 2, Phase.AGGREGATED: 3,
         Phase.COMMITTED: 4, Phase.ABORTED: 4}


RARE = st.sampled_from([False] * 8 + [True])      # adversarial variants are the exception, so runs go deep
OFTEN = st.sampled_from([True] * 6 + [False])


def core(sm: RoundStateMachine) -> dict:
    """Everything a ChaosMark must leave alone: all of the state except the bookkeeping fields."""
    s = json.loads(sm.snapshot())
    for k in ("applied_index", "rejected", "fired"):
        s.pop(k)
    return s


def secagg_inputs(r) -> int:
    return sum(len(g["survivors"]) for g in r.groups.values() if len(g["survivors"] or []) >= g["threshold"])


class RoundMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.sm = RoundStateMachine()     # periodically replaced by restore(snapshot())
        self.ref = RoundStateMachine()    # never snapshotted
        self.log: list[tuple[int, bytes]] = []
        self.closed_json: dict[int, str] = {}  # round id -> its state when it closed
        self.prev_phase: dict[int, Phase] = {}
        self.ok_accepts: set[tuple[int, str]] = set()
        self.commits = 0
        self.obeyed: set[int] = set()  # rounds a policy-abiding leader closed

    # ------------------------------------------------------------------ driver
    def push(self, **kw) -> bool:
        cmd = pb.RoundCommand(**kw)
        idx = self.sm.applied_index + 1
        self.log.append((idx, cmd.SerializeToString()))
        a, b = self.sm.apply(idx, cmd), self.ref.apply(idx, cmd)
        assert a == b, "restored machine and never-snapshotted machine disagree on a command"
        return a

    def cur(self):
        return self.sm.open_round()

    # ------------------------------------------------------------------ rules
    @rule(secagg=st.booleans(), n=st.integers(2, 5), bad_base=RARE, bad_id=RARE)
    def open_round(self, secagg, n, bad_base, bad_id):
        cohort = CLIENTS[:n]
        groups = [pb.Group(group_id=0, members=cohort, threshold=2)] if secagg else []
        rid = self.sm.next_round_id + (1 if bad_id else 0)
        base = "b" * 64 if (bad_base and self.sm.model_hash) else (self.sm.model_hash or H)
        open_before = self.sm.current is not None
        ok = self.push(open=pb.OpenRound(round_id=rid, base_model_hash=base, cohort=cohort,
                                         deadline_unix_ms=1_000, secagg=secagg, groups=groups))
        assert not (ok and open_before), "a second round opened while one was open"
        if ok:
            assert self.sm.current == rid and self.sm.rounds[rid].cohort == sorted(cohort)

    @rule(who=st.sampled_from(CLIENTS * 3 + ["outsider"]), rid_off=st.sampled_from([0] * 8 + [-1, 1]),
          weight=st.sampled_from([1.0, 1.0, 3.0, 0.0]), h=st.sampled_from(["1" * 64, "2" * 64]))
    def accept(self, who, rid_off, weight, h):
        rid = max(0, (self.sm.current if self.sm.current is not None else self.sm.next_round_id - 1) + rid_off)
        r = self.sm.rounds.get(rid)
        before = (r.phase, dict(r.accepted)) if r is not None else None
        ok = self.push(accept=pb.UpdateAccepted(round_id=rid, client_id=who, update_hash=h, n_samples=5,
                                                weight=weight))
        if ok:
            assert before is not None and before[0] == Phase.COLLECTING, "accepted outside COLLECTING"
            assert who not in before[1], "accepted a client twice"
            assert (rid, who) not in self.ok_accepts
            self.ok_accepts.add((rid, who))
            assert who in r.cohort and weight > 0
        elif before is not None:
            assert dict(self.sm.rounds[rid].accepted) == before[1], "a rejected accept changed the accepted set"

    @rule(extra=st.integers(0, 10_000))
    def extend(self, extra):
        r = self.cur()
        if r is not None:
            self.push(extend=pb.DeadlineExtended(round_id=r.round_id, deadline_unix_ms=r.deadline_unix_ms + extra - 50))
            assert r.deadline_unix_ms >= 1_000  # an extension never moves the deadline backwards

    @precondition(lambda self: self.cur() is not None and self.cur().secagg)
    @rule(mask=st.sampled_from([31] * 5 + [7, 3, 29, 14]), repeat=RARE)
    def keys(self, mask, repeat):
        r = self.cur()
        members = r.groups[0]["members"]
        holders = [m for i, m in enumerate(members) if mask >> i & 1]
        self.push(keys=pb.KeysCommitted(round_id=r.round_id, group_id=0, key_holders=holders, roster_hash="f" * 64))
        if repeat:
            assert not self.push(keys=pb.KeysCommitted(round_id=r.round_id, group_id=0, key_holders=holders,
                                                       roster_hash="e" * 64)), "key holders re-committed"

    @precondition(lambda self: self.cur() is not None and self.cur().secagg)
    @rule(corrupt=st.sampled_from(["none"] * 6 + ["drop_one", "overlap", "stranger"]))
    def survivors(self, corrupt):
        r = self.cur()
        g = r.groups[0]
        holders = list(g["key_holders"] or [])
        S = [c for c in holders if c in r.accepted]
        D = [c for c in holders if c not in r.accepted]
        if corrupt == "none" and len(S) < K and r.phase == Phase.COLLECTING:
            return  # an honest leader waits for more inputs before fixing S and D
        if corrupt == "drop_one" and S:
            S = S[1:]
        elif corrupt == "overlap" and S:
            D = D + S[:1]
        elif corrupt == "stranger":
            S = S + ["outsider"]
        ok = self.push(survivors=pb.SurvivorsCommitted(round_id=r.round_id, group_id=0, survivors=S, dropouts=D))
        if ok:
            assert r.groups[0]["survivors"] == sorted(S)  # partition properties: check_secagg()
        again = self.push(survivors=pb.SurvivorsCommitted(round_id=r.round_id, group_id=0, survivors=[], dropouts=[]))
        assert not again, "survivor sets changed after being fixed"

    def _may_aggregate(self, r) -> bool:
        """The leader's policy: close only with >= K inputs (SecAgg: surviving groups' members)."""
        if r.secagg:
            return r.phase == Phase.SURVIVORS and secagg_inputs(r) >= K
        return r.phase == Phase.COLLECTING and len(r.accepted) >= K

    @precondition(lambda self: self.cur() is not None)
    @rule(bad_digest=RARE, obey_policy=OFTEN)
    def aggregated(self, bad_digest, obey_policy):
        r = self.cur()
        if obey_policy and not self._may_aggregate(r):
            return
        if r.secagg and r.phase != Phase.SURVIVORS:
            return  # the machine accepts this today; see test_secagg_round_cannot_aggregate_before_survivors
        digest = "0" * 64 if bad_digest else r.accepted_set_digest()
        ok = self.push(aggregated=pb.Aggregated(round_id=r.round_id, result_hash="d" * 64, accepted_set_hash=digest))
        assert not (ok and bad_digest), "aggregated with a digest that is not the logged accepted set"
        if ok and obey_policy:
            self.obeyed.add(r.round_id)

    @precondition(lambda self: self.cur() is not None)
    @rule(n_accept=st.integers(0, 5), stop_after=st.integers(0, 4))
    def honest_leader(self, n_accept, stop_after):
        """Walk the open round forward as a correct leader would, stopping at a random step, so
        the random walk reaches committed rounds (and their invariants) often."""
        r = self.cur()
        rid = r.round_id
        steps = 0
        if r.secagg and r.phase == Phase.KEYS:
            self.push(keys=pb.KeysCommitted(round_id=rid, group_id=0, key_holders=r.groups[0]["members"],
                                            roster_hash="f" * 64))
        for c in r.cohort[:n_accept]:
            self.push(accept=pb.UpdateAccepted(round_id=rid, client_id=c, update_hash="3" * 64,
                                               n_samples=2, weight=2.0))
        if r.secagg and r.phase == Phase.COLLECTING and len(r.accepted) >= K and stop_after > steps:
            holders = r.groups[0]["key_holders"]
            self.push(survivors=pb.SurvivorsCommitted(round_id=rid, group_id=0, survivors=sorted(r.accepted),
                                                      dropouts=[c for c in holders if c not in r.accepted]))
            steps += 1
        if self._may_aggregate(r) and stop_after > steps:
            assert self.push(aggregated=pb.Aggregated(round_id=rid, result_hash="d" * 64,
                                                      accepted_set_hash=r.accepted_set_digest()))
            self.obeyed.add(rid)
            steps += 1
            if stop_after > steps:
                self.commits += 1
                assert self.push(committed=pb.Committed(round_id=rid, model_hash=f"{self.commits:064x}",
                                                        accepted_count=len(r.accepted)))

    @precondition(lambda self: self.cur() is not None)
    @rule(bad_count=RARE)
    def committed(self, bad_count):
        r = self.cur()
        n = len(r.accepted) + (1 if bad_count else 0)
        self.commits += 1
        ok = self.push(committed=pb.Committed(round_id=r.round_id, model_hash=f"{self.commits:064x}", accepted_count=n))
        assert not (ok and bad_count)
        if ok:
            assert self.sm.model_hash == f"{self.commits:064x}" and self.sm.current is None

    @precondition(lambda self: self.cur() is not None)
    @rule(really=st.sampled_from([False] * 6 + [True]))
    def aborted(self, really):
        r = self.cur()
        if not really:
            return
        assert self.push(aborted=pb.Aborted(round_id=r.round_id, reason="test"))
        assert self.sm.rounds[r.round_id].phase == Phase.ABORTED and self.sm.current is None

    @rule(rid=st.integers(0, 3), point=st.sampled_from(["collecting", "after_aggregated"]))
    def chaos(self, rid, point):
        before = core(self.sm)
        first = (rid, point) not in self.sm.fired
        ok = self.push(chaos=pb.ChaosMark(round_id=rid, point=point, node="r0"))
        assert ok == first, "a ChaosMark is accepted exactly once per (round, point)"
        assert core(self.sm) == before, "a ChaosMark changed round state"

    @rule()
    def snapshot_restore(self):
        snap = self.sm.snapshot()
        self.sm = RoundStateMachine.restore(snap)
        assert self.sm.snapshot() == snap

    @rule()
    def stale_index_refused(self):
        with pytest.raises(ValueError):
            self.sm.apply(self.sm.applied_index, pb.RoundCommand(aborted=pb.Aborted(round_id=0)))

    # ------------------------------------------------------------------ invariants
    @invariant()
    def rounds_are_consistent(self):
        sm = self.sm
        assert sm.snapshot() == self.ref.snapshot(), "snapshot/restore changed behaviour"
        assert sorted(sm.rounds) == list(range(sm.next_round_id)), "round ids not contiguous"
        open_rounds = [r.round_id for r in sm.rounds.values() if not r.closed]
        assert open_rounds == ([] if sm.current is None else [sm.current]), "not exactly the current round open"
        committed = [r for r in sorted(sm.rounds.values(), key=lambda x: x.round_id) if r.phase == Phase.COMMITTED]
        assert sm.committed_rounds == len(committed)
        genesis = sm.rounds[0].base_model_hash if sm.rounds else ""
        assert sm.model_hash == (committed[-1].model_hash if committed else genesis)
        for r in sm.rounds.values():
            assert set(r.accepted) <= set(r.cohort)
            assert all(a.weight > 0 for a in r.accepted.values())
            prev = self.prev_phase.get(r.round_id)
            assert prev is None or ORDER[r.phase] >= ORDER[prev], "phase moved backwards"
            assert prev not in (Phase.COMMITTED, Phase.ABORTED) or r.phase == prev, "a closed round reopened"
            self.prev_phase[r.round_id] = r.phase
            snap = json.dumps(sm.rounds[r.round_id].accepted, default=lambda a: a.__dict__, sort_keys=True) \
                + r.phase.value + r.model_hash + r.result_hash + r.abort_reason
            if r.closed:
                assert self.closed_json.setdefault(r.round_id, snap) == snap, "a closed round changed"
            if r.phase == Phase.COMMITTED:
                assert r.model_hash and r.result_hash and r.accepted_set_hash == r.accepted_set_digest()
                if r.round_id in self.obeyed:
                    n = secagg_inputs(r) if r.secagg else len(r.accepted)
                    assert n >= K, "a policy-abiding leader committed below K"
            if r.secagg:
                self.check_secagg(r)

    @staticmethod
    def check_secagg(r):
        for g in r.groups.values():
            assert set(g["key_holders"] or []) <= set(g["members"])
            if g["survivors"] is not None:
                S, D = set(g["survivors"]), set(g["dropouts"])
                assert not S & D and S | D == set(g["key_holders"]), "S and D do not partition U2"
                assert S <= set(r.accepted), "survivors outside the accepted set"
        if r.phase in (Phase.SURVIVORS, Phase.AGGREGATED, Phase.COMMITTED):
            assert all(g["survivors"] is not None for g in r.groups.values())
        if r.phase == Phase.KEYS:
            assert not r.accepted, "an input accepted before keys were committed"

    @invariant()
    def replaying_the_log_is_deterministic(self):
        fresh = RoundStateMachine()
        for idx, raw in self.log:
            fresh.apply(idx, pb.RoundCommand.FromString(raw))
        assert fresh.snapshot() == self.sm.snapshot()
        assert [i for i, _ in self.log] == list(range(1, len(self.log) + 1))


RoundMachine.TestCase.settings = settings(max_examples=60, stateful_step_count=50, deadline=None,
                                          suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
TestRoundMachine = RoundMachine.TestCase


# ---------------------------------------------------------------- directed checks of the same properties
def _run_commands(cmds: list[pb.RoundCommand]) -> RoundStateMachine:
    sm = RoundStateMachine()
    for i, c in enumerate(cmds, 1):
        sm.apply(i, c)
    return sm


def test_replay_of_the_same_log_on_two_machines_and_after_restore_is_identical():
    cmds = [pb.RoundCommand(open=pb.OpenRound(round_id=0, base_model_hash=H, cohort=["c0", "c1"], deadline_unix_ms=1))]
    cmds += [pb.RoundCommand(accept=pb.UpdateAccepted(round_id=0, client_id=c, update_hash=H, n_samples=1, weight=1.0))
             for c in ("c0", "c1", "c0")]
    cmds += [pb.RoundCommand(chaos=pb.ChaosMark(round_id=0, point="collecting", node="r1"))] * 2
    a, b = _run_commands(cmds), _run_commands(cmds)
    assert a.snapshot() == b.snapshot()
    assert [r for _, r in a.rejected] == ["c0 already accepted", "failpoint collecting@0 already fired"]
    mid = _run_commands(cmds[:2])
    resumed = RoundStateMachine.restore(mid.snapshot())
    for i, c in enumerate(cmds[2:], 3):
        resumed.apply(i, c)
    assert resumed.snapshot() == a.snapshot()


def test_secagg_round_cannot_aggregate_before_survivors():
    sm = RoundStateMachine()
    sm.apply(1, pb.RoundCommand(open=pb.OpenRound(
        round_id=0, base_model_hash=H, cohort=["c0", "c1"], deadline_unix_ms=1, secagg=True,
        groups=[pb.Group(group_id=0, members=["c0", "c1"], threshold=2)])))
    sm.apply(2, pb.RoundCommand(keys=pb.KeysCommitted(round_id=0, group_id=0, key_holders=["c0", "c1"],
                                                      roster_hash="f" * 64)))
    assert sm.rounds[0].phase == Phase.COLLECTING
    ok = sm.apply(3, pb.RoundCommand(aggregated=pb.Aggregated(
        round_id=0, result_hash="d" * 64, accepted_set_hash=sm.rounds[0].accepted_set_digest())))
    assert not ok and sm.rounds[0].phase == Phase.COLLECTING

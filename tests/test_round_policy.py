import math

from dfl.core.round_policy import DeadlinePolicy, Outcome

FIXED = {"policy": "fixed", "fixed_s": 10.0, "min_s": 1.0, "mult": 3.0, "window": 5,
         "cap_s": 100.0, "extension_frac": 0.5}


def test_commit_with_k_on_time_and_late_rejected():
    p = DeadlinePolicy(FIXED)
    d = p.decide({"a": 1.0, "b": 2.0, "c": 9.0, "d": 40.0, "e": math.inf}, k=3)
    assert d.outcome is Outcome.COMMIT
    assert d.accepted == ["a", "b", "c"]
    assert d.late == ["d"]          # arrived, but after T
    assert not d.extended


def test_single_extension_rescues_round():
    p = DeadlinePolicy(FIXED)
    d = p.decide({"a": 1.0, "b": 2.0, "c": 14.0}, k=3)  # c makes it within T * 1.5 = 15
    assert d.extended and d.outcome is Outcome.COMMIT and d.deadline_s == 15.0


def test_abort_when_fewer_than_k_after_extension():
    p = DeadlinePolicy(FIXED)
    d = p.decide({"a": 1.0, "b": math.inf, "c": 16.0}, k=2)
    assert d.outcome is Outcome.ABORT and d.extended and d.late == ["c"]


def test_adaptive_deadline_tracks_median_and_clamps():
    p = DeadlinePolicy({**FIXED, "policy": "adaptive", "min_s": 30.0, "cap_s": 120.0})
    assert p.deadline() == 120.0     # no history yet
    p.observe([5.0, 6.0, 7.0])
    assert p.deadline() == 30.0      # 3 * 6 = 18, clamped up to min
    for _ in range(5):
        p.observe([20.0])
    assert p.deadline() == 60.0

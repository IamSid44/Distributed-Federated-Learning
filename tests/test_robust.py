import random

import pytest
import torch

from dfl.interfaces import RoundContext, Shard, WeightedInput
from dfl.plugins.aggregators import build_aggregator
from dfl.plugins.attacks import ALIE, AdaptiveBackdoor, Backdoor, LabelFlip, SignFlip, stamp_trigger


def ctx():
    return RoundContext(round_id=1, root_seed=0, global_model=torch.zeros(4), cfg={})


def honest_and_bad(n_honest=7, n_bad=2, d=50, bad_value=100.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    honest = [torch.randn(d, generator=g) * 0.1 + 1.0 for _ in range(n_honest)]
    bad = [torch.full((d,), bad_value) for _ in range(n_bad)]
    inputs = [WeightedInput(f"h{i}", v, 1.0) for i, v in enumerate(honest)]
    inputs += [WeightedInput(f"z{i}", v, 1.0) for i, v in enumerate(bad)]
    return inputs, torch.stack(honest).mean(dim=0)


@pytest.mark.parametrize("cfg", [
    {"aggregator": "median"},
    {"aggregator": "trimmed_mean", "params": {"beta": 0.25}},
    {"aggregator": "krum", "params": {"f": 2}},
    {"aggregator": "multikrum", "params": {"f": 2, "multi": 4}},
])
def test_robust_aggregators_ignore_large_outliers(cfg):
    inputs, honest_mean = honest_and_bad()
    out = build_aggregator(cfg).aggregate(inputs, ctx())
    assert (out - honest_mean).abs().max() < 0.3
    fedavg = build_aggregator({"aggregator": "fedavg"}).aggregate(inputs, ctx())
    assert (fedavg - honest_mean).abs().max() > 10  # the undefended baseline is hijacked


def test_normclip_bounds_influence():
    inputs, honest_mean = honest_and_bad(n_bad=1, bad_value=1000.0)
    out = build_aggregator({"aggregator": "normclip"}).aggregate(inputs, ctx())
    # clipped to the median norm, the attacker moves the mean by at most bound / n per unit direction
    assert (out - honest_mean).norm() < 2 * honest_mean.norm()


def test_fltrust_zeroes_updates_opposed_to_the_server():
    inputs, honest_mean = honest_and_bad(n_bad=2, bad_value=-5.0)
    c = ctx()
    c.extra["server_update"] = honest_mean * 0.5
    out = build_aggregator({"aggregator": "fltrust"}).aggregate(inputs, c)
    assert all(t == 0.0 for t in c.extra["fltrust_trust"][-2:])  # sorted ids: z0, z1 last
    assert torch.nn.functional.cosine_similarity(out, honest_mean, dim=0) > 0.99


@pytest.mark.parametrize("name", ["median", "trimmed_mean", "krum", "multikrum", "normclip"])
def test_bit_identical_under_any_input_order(name):
    inputs, _ = honest_and_bad(seed=3)
    agg = build_aggregator({"aggregator": name, "params": {"f": 2}})
    shuffled = list(inputs)
    random.Random(1).shuffle(shuffled)
    assert torch.equal(agg.aggregate(inputs, ctx()), agg.aggregate(shuffled, ctx()))


def test_group_sums_are_compared_by_mean():
    # Two honest groups of different sizes and one poisoned group: compared as sums, the big
    # honest group would look like the outlier; compared as means, the poisoned one does.
    a = WeightedInput("g0", torch.full((8,), 1.0) * 50, 50.0, is_sum=True)   # mean 1.0
    b = WeightedInput("g1", torch.full((8,), 1.1) * 5, 5.0, is_sum=True)     # mean 1.1
    c = WeightedInput("g2", torch.full((8,), 9.0) * 5, 5.0, is_sum=True)     # mean 9.0
    out = build_aggregator({"aggregator": "median"}).aggregate([a, b, c], ctx())
    assert torch.allclose(out, torch.full((8,), 1.1))


# ---------------------------------------------------------------- attacks
def test_label_flip_and_sign_flip():
    s = Shard("c0", torch.zeros(5, 1, 4, 4), torch.tensor([0, 1, 2, 8, 9]))
    assert LabelFlip(10).poison_shard(s, ctx()).y.tolist() == [9, 8, 7, 1, 0]
    assert torch.equal(SignFlip(2.0).corrupt(torch.ones(3), s, ctx()), torch.full((3,), -2.0))


def test_backdoor_stamps_and_relabels_the_chosen_fraction():
    x = torch.zeros(20, 1, 28, 28)
    s = Shard("c0", x, torch.full((20,), 5))
    b = Backdoor(target=0, poison_frac=0.5)
    b.trigger_value = 1.0  # the shard is all zeros, so set the trigger brightness explicitly
    p = b.poison_shard(s, ctx())
    poisoned = (p.y == 0)
    assert int(poisoned.sum()) == 10
    assert torch.all(p.x[poisoned][..., -5:-1, -5:-1] == 1.0)
    assert torch.all(p.x[~poisoned] == 0.0)
    assert torch.equal(stamp_trigger(x[:1], 4, 1.0)[..., -5:-1, -5:-1], torch.ones(1, 1, 4, 4))


def test_alie_and_adaptive_use_benign_statistics():
    c = ctx()
    c.extra.update(benign_mean=torch.ones(4), benign_std=torch.full((4,), 0.5), benign_norm_median=3.0)
    a = ALIE(n_clients=20, n_malicious=4)
    assert a.z > 0
    assert torch.allclose(a.corrupt(torch.zeros(4), None, c), torch.ones(4) - a.z * 0.5)
    out = AdaptiveBackdoor(norm_factor=1.0).corrupt(torch.full((4,), 100.0), None, c)
    assert abs(float(out.norm()) - 3.0) < 1e-5


# ---------------------------------------------------------------------- F1: Krum guarantee flag
def _krum_inputs(m: int, d: int = 8):
    g = torch.Generator().manual_seed(1)
    return [WeightedInput(f"c{i:02d}", torch.randn(d, generator=g), 1.0) for i in range(m)]


@pytest.mark.parametrize("m, f, holds", [(7, 2, True), (6, 2, False), (5, 1, True), (4, 1, False), (3, 1, False)])
def test_krum_flags_when_guarantee_fails(m, f, holds):
    c = ctx()
    build_aggregator({"aggregator": "krum", "params": {"f": f}}).aggregate(_krum_inputs(m), c)
    assert c.extra["krum_guarantee"] is holds  # holds iff m > 2f + 2
    assert c.extra["krum_m"] == m and c.extra["krum_f_requested"] == f


def test_krum_warns_once_and_keeps_clamping(caplog):
    import logging

    from dfl.plugins.aggregators import robust

    robust._warned.clear()
    with caplog.at_level(logging.WARNING, logger=robust.__name__):
        for _ in range(3):
            c = ctx()
            out = build_aggregator({"aggregator": "krum", "params": {"f": 3}}).aggregate(_krum_inputs(6), c)
    warnings = [r for r in caplog.records if "does not satisfy" in r.getMessage()]
    assert len(warnings) == 1  # a repeated (m, f) is reported once
    assert c.extra["krum_f"] == 3  # clamped to m - 3, behaviour unchanged
    assert out.shape == (8,)


def test_krum_f_frac_flag_uses_the_fraction_of_inputs():
    for m, frac, holds in [(10, 0.3, True), (8, 0.3, True), (8, 0.4, False)]:
        c = ctx()
        build_aggregator({"aggregator": "krum", "params": {"f_frac": frac}}).aggregate(_krum_inputs(m), c)
        assert c.extra["krum_guarantee"] is holds, (m, frac)


# ---------------------------------------------------------------------- F2: individual updates
@pytest.mark.parametrize("name, needs", [
    ("fedavg", False), ("fedprox", False), ("median", True), ("trimmed_mean", True), ("krum", True),
    ("multikrum", True), ("normclip", True), ("fltrust", True)])
def test_needs_individual_updates_flags(name, needs):
    assert build_aggregator({"aggregator": name}).needs_individual_updates is needs

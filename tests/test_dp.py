import math

import numpy as np
import pytest
import torch

from dfl.interfaces import RoundContext
from dfl.plugins.transforms import (
    ClientPipeline,
    Clip,
    GaussianNoise,
    StochasticQuantize,
    build_pipeline,
    scale_bits_for,
)
from dfl.privacy.accounting import epsilon
from dfl.privacy.mia import auc


def ctx(cid="c0", r=0, k=1):
    return RoundContext(r, 7, torch.zeros(1), {}, client_id=cid, min_participants=k)


def test_clip_bounds_norm_and_leaves_small_updates_alone():
    c = Clip(1.0)
    big = torch.full((100,), 1.0)
    assert float(c.apply(big, ctx()).norm()) == pytest.approx(1.0, rel=1e-6)
    small = torch.full((4,), 0.1)
    assert torch.equal(c.apply(small, ctx()), small)
    assert (c.clipped, c.seen) == (1, 2)


def test_weight_applied_after_clip():
    p = ClientPipeline([Clip(2.0)])
    out = p.run(torch.full((100,), 5.0), 0.5, ctx())
    assert float(out.norm()) == pytest.approx(1.0, rel=1e-6)  # clip to 2, then weight 0.5


def test_distributed_noise_of_k_clients_sums_to_target_variance():
    sigma, c, k = 0.8, 1.5, 16
    t = GaussianNoise(sigma, c)
    total = sum(t.apply(torch.zeros(200_000), ctx(f"c{i}", k=k)) for i in range(k))
    assert float(total.std()) == pytest.approx(sigma * c, rel=0.01)


def test_noise_is_deterministic_per_client_and_round():
    t = GaussianNoise(1.0, 1.0)
    a = t.apply(torch.zeros(10), ctx("c1", r=3))
    assert torch.equal(a, t.apply(torch.zeros(10), ctx("c1", r=3)))
    assert not torch.equal(a, t.apply(torch.zeros(10), ctx("c2", r=3)))


def test_quantize_is_unbiased_and_cohort_sum_cannot_saturate():
    c, sigma, k, cohort = 1.0, 1.0, 70, 100
    s = scale_bits_for(c, sigma, k, cohort)
    assert cohort * (c + 6 * sigma * c / math.sqrt(k)) * 2**s < 2**31
    q = StochasticQuantize(s, cohort)
    x = torch.full((100_000,), 0.3 / 2**s)  # a third of a quantization step
    assert float(q.apply(x, ctx()).mean()) == pytest.approx(float(x[0]), rel=0.02)
    pipe = build_pipeline({"mode": "distributed", "clip": c, "sigma": sigma}, k, cohort)
    for i in range(cohort):
        pipe.run(torch.randn(1000) * 10, 1.0, ctx(f"c{i}", k=k))
    assert pipe.get(StochasticQuantize).saturated == 0


def test_epsilon_falls_with_noise_and_grows_with_rounds():
    assert epsilon(2.0, 0.1, 50, 1e-5) < epsilon(1.0, 0.1, 50, 1e-5) < epsilon(0.5, 0.1, 50, 1e-5)
    assert epsilon(1.0, 0.1, 50, 1e-5) < epsilon(1.0, 0.1, 100, 1e-5)
    assert epsilon(1.0, 0.02, 50, 1e-5) < epsilon(1.0, 0.1, 50, 1e-5)


def test_auc():
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    r = np.random.default_rng(0)
    assert abs(auc(r.normal(size=5000), r.normal(size=5000)) - 0.5) < 0.02

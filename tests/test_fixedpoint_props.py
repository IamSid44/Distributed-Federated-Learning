"""Properties of fixed-point FedAvg: invariance to input order (every permutation, bit for bit),
agreement with float FedAvg within the quantization error bound, and the overflow guards
(`encode` raises instead of wrapping or saturating; `checked_sum` refuses any set whose worst
case could overflow int64)."""

import itertools
import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from dfl.common import fixedpoint
from dfl.interfaces import RoundContext, WeightedInput
from dfl.plugins.aggregators.fedavg import FedAvg

CTX = RoundContext(round_id=0, root_seed=0, global_model=torch.zeros(4), cfg={})
PROP = settings(max_examples=60, deadline=None)

floats = st.floats(-8, 8, allow_nan=False, allow_infinity=False, width=32)
weights = st.floats(0.5, 500.0, allow_nan=False, allow_infinity=False, width=32)
batches = st.integers(1, 6).flatmap(lambda m: st.tuples(
    st.lists(st.lists(floats, min_size=5, max_size=5), min_size=m, max_size=m),
    st.lists(weights, min_size=m, max_size=m)))


def inputs_of(vecs, ws) -> list[WeightedInput]:
    return [WeightedInput(f"c{i}", torch.tensor(v), float(w)) for i, (v, w) in enumerate(zip(vecs, ws, strict=True))]


@PROP
@given(batches, st.sampled_from([12, 16, 24]))
def test_every_permutation_of_the_inputs_gives_the_same_bits(batch, bits):
    vecs, ws = batch
    ins = inputs_of(vecs, ws)
    agg = FedAvg(fixed_point_bits=bits)
    ref = agg.aggregate(ins, CTX)
    perms = itertools.islice(itertools.permutations(ins), 24)  # all of them for m <= 4, 24 otherwise
    for p in perms:
        assert torch.equal(agg.aggregate(list(p), CTX), ref)


@PROP
@given(batches, st.sampled_from([10, 16, 24]))
def test_fixed_point_matches_float_fedavg_within_the_quantization_bound(batch, bits):
    vecs, ws = batch
    ins = inputs_of(vecs, ws)
    m, total_w = len(ins), sum(float(i.weight) for i in ins)
    exact = FedAvg(fixed_point_bits=None).aggregate(ins, CTX).to(torch.float64)
    fixed = FedAvg(fixed_point_bits=bits).aggregate(ins, CTX).to(torch.float64)
    # each of m weighted terms is rounded to a multiple of 2^-bits (error <= 2^-(bits+1)); the sum is
    # divided by the total weight; both results are then rounded to float32 (relative 2^-24 each)
    quant = m * 2.0 ** -(bits + 1) / total_w
    f32 = 2.0 ** -23 * torch.maximum(exact.abs(), fixed.abs())
    assert bool((fixed - exact).abs().le(quant + f32 + 1e-12).all()), ((fixed - exact).abs().max(), quant)


@PROP
@given(batches)
def test_result_is_a_convex_combination_of_the_inputs(batch):
    vecs, ws = batch
    out = FedAvg().aggregate(inputs_of(vecs, ws), CTX)
    lo, hi = torch.tensor(vecs).min(0).values, torch.tensor(vecs).max(0).values
    # weighted terms are x * w in float32, so allow a few float32 ulps beyond the convex hull
    slack = 1e-5 * (1 + hi.abs().max().item())
    assert bool(((out >= lo - slack) & (out <= hi + slack)).all())


def test_weights_scale_invariance_and_equal_weight_mean():
    vecs = [[1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 2.0, 1.0, 0.0, -1.0]]
    a = FedAvg().aggregate(inputs_of(vecs, [1.0, 1.0]), CTX)
    b = FedAvg().aggregate(inputs_of(vecs, [8.0, 8.0]), CTX)
    assert torch.equal(a, b) and torch.allclose(a, torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0]))


def test_empty_and_nonpositive_weights_are_refused():
    with pytest.raises(ValueError):
        FedAvg().aggregate([], CTX)
    for w in (0.0, -1.0):
        with pytest.raises(ValueError):
            FedAvg().aggregate([WeightedInput("a", torch.ones(4), w)], CTX)


# ---------------------------------------------------------------- encode / decode
@PROP
@given(st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=1, max_size=20), st.sampled_from([0, 8, 24, 32]))
def test_roundtrip_error_is_at_most_half_a_quantum(xs, bits):
    x = torch.tensor(xs, dtype=torch.float64)
    back = fixedpoint.decode(fixedpoint.encode(x, bits), bits)
    assert bool((back - x).abs().le(2.0 ** -(bits + 1)).all())


def test_encode_raises_instead_of_saturating_at_the_int64_guard():
    s = 0
    just_below = float(fixedpoint.INT64_SAFE - 512)  # largest float64 below 2^62
    q = fixedpoint.encode(torch.tensor([just_below, -just_below], dtype=torch.float64), s)
    assert q.abs().max() < fixedpoint.INT64_SAFE
    for bad in (float(fixedpoint.INT64_SAFE), -float(fixedpoint.INT64_SAFE), 1e30, math.inf, -math.inf):
        with pytest.raises(OverflowError):
            fixedpoint.encode(torch.tensor([0.0, bad], dtype=torch.float64), s)
    with pytest.raises(OverflowError):  # the same value is fine with fewer fractional bits
        fixedpoint.encode(torch.tensor([2.0 ** 40]), 24)
    fixedpoint.encode(torch.tensor([2.0 ** 40]), 20)


@PROP
@given(st.lists(st.lists(st.integers(-2**40, 2**40), min_size=3, max_size=3), min_size=1, max_size=8))
def test_checked_sum_is_exact_integer_addition_in_any_order(rows):
    qs = [torch.tensor(r, dtype=torch.int64) for r in rows]
    want = [sum(col) for col in zip(*rows, strict=True)]
    assert fixedpoint.checked_sum(qs).tolist() == want
    assert fixedpoint.checked_sum(list(reversed(qs))).tolist() == want


def test_checked_sum_refuses_worst_case_overflow():
    big = torch.tensor([2**61, 0], dtype=torch.int64)
    with pytest.raises(OverflowError):
        fixedpoint.checked_sum([big, big])             # 2^61 + 2^61 = 2^62: at the guard
    ok = torch.tensor([2**61 - 1, 0], dtype=torch.int64)
    assert fixedpoint.checked_sum([ok, ok]).tolist() == [2**62 - 2, 0]
    with pytest.raises(OverflowError):                  # opposite signs would not overflow, but the guard is worst-case
        fixedpoint.checked_sum([big, -big])
    with pytest.raises(ValueError):
        fixedpoint.checked_sum([])


def test_fedavg_surfaces_overflow_rather_than_returning_garbage():
    ins = [WeightedInput("a", torch.tensor([1e12, 0, 0, 0]), 1.0), WeightedInput("b", torch.zeros(4), 1.0)]
    with pytest.raises(OverflowError):
        FedAvg(fixed_point_bits=24).aggregate(ins, CTX)
    assert FedAvg(fixed_point_bits=8).aggregate(ins, CTX)[0].item() == pytest.approx(5e11)  # fewer bits: fits


def test_nan_is_rejected_like_inf():
    try:
        q = fixedpoint.encode(torch.tensor([float("nan"), 1.0]), 24)
    except (OverflowError, ValueError):
        return
    raise AssertionError(f"NaN silently encoded as {q.tolist()}")

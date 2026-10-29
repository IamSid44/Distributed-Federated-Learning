import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from dfl.interfaces import RoundContext, WeightedInput
from dfl.plugins.aggregators.fedavg import FedAvg

CTX = RoundContext(round_id=0, root_seed=0, global_model=torch.zeros(3), cfg={})


def test_hand_computed_weighted_average():
    # n = 1, 2, 7  ->  weights 0.1, 0.2, 0.7
    inputs = [
        WeightedInput("a", torch.tensor([1.0, 0.0, 10.0]), 1.0),
        WeightedInput("b", torch.tensor([2.0, 1.0, 0.0]), 2.0),
        WeightedInput("c", torch.tensor([3.0, 0.0, 0.0]), 7.0),
    ]
    expected = torch.tensor([0.1 * 1 + 0.2 * 2 + 0.7 * 3, 0.2, 1.0])
    for bits in (None, 24):
        out = FedAvg(fixed_point_bits=bits).aggregate(inputs, CTX)
        assert torch.allclose(out, expected, atol=1e-6), (bits, out)


def test_group_sum_inputs_match_individual_inputs():
    a, b = torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0])
    individual = [WeightedInput("a", a, 3.0), WeightedInput("b", b, 1.0)]
    as_sum = [WeightedInput("g0", 3.0 * a + 1.0 * b, 4.0, is_sum=True)]
    agg = FedAvg()
    assert torch.equal(agg.aggregate(individual, CTX), agg.aggregate(as_sum, CTX))


vectors = st.lists(
    st.lists(st.floats(-5, 5, allow_nan=False, width=32), min_size=4, max_size=4),
    min_size=1, max_size=8,
)


@settings(max_examples=200, deadline=None)
@given(vectors, st.randoms(use_true_random=False))
def test_fixed_point_result_is_bit_identical_under_any_arrival_order(vecs, rnd):
    inputs = [WeightedInput(f"c{i}", torch.tensor(v), float(i + 1)) for i, v in enumerate(vecs)]
    shuffled = list(inputs)
    rnd.shuffle(shuffled)
    agg = FedAvg(fixed_point_bits=24)
    assert torch.equal(agg.aggregate(inputs, CTX), agg.aggregate(shuffled, CTX))


@settings(max_examples=100, deadline=None)
@given(vectors)
def test_fixed_point_close_to_float(vecs):
    inputs = [WeightedInput(f"c{i}", torch.tensor(v), float(i + 1)) for i, v in enumerate(vecs)]
    exact = FedAvg(fixed_point_bits=None).aggregate(inputs, CTX)
    fixed = FedAvg(fixed_point_bits=24).aggregate(inputs, CTX)
    assert torch.allclose(exact, fixed, atol=2**-20)

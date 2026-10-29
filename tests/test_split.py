import numpy as np
import pytest

from dfl.data import split

LABELS = np.repeat(np.arange(10), 600)  # 6000 samples, 10 balanced classes
N = 5


def _is_partition(s: split.Split, n_total: int) -> bool:
    allix = np.concatenate(s.indices)
    return len(allix) == n_total and len(np.unique(allix)) == n_total


@pytest.mark.parametrize("cfg", [
    {"kind": "iid"},
    {"kind": "dirichlet", "alpha": 0.1},
    {"kind": "dirichlet", "alpha": 1.0},
    {"kind": "pathological", "classes_per_client": 2},
    {"kind": "quantity", "beta": 0.5},
])
def test_every_split_is_a_partition(cfg):
    s = split.make_split(cfg, LABELS, N, np.random.default_rng(0))
    assert s.n_clients == N
    assert _is_partition(s, len(LABELS))


def test_same_seed_same_digest_different_seed_different_digest():
    a = split.dirichlet(LABELS, N, 0.5, np.random.default_rng(1))
    b = split.dirichlet(LABELS, N, 0.5, np.random.default_rng(1))
    c = split.dirichlet(LABELS, N, 0.5, np.random.default_rng(2))
    assert a.digest() == b.digest() != c.digest()


def test_pathological_gives_each_client_two_classes():
    s = split.pathological(LABELS, N, 2, np.random.default_rng(0))
    for ix in s.indices:
        assert len(np.unique(LABELS[ix])) == 2


def test_lower_alpha_means_more_skew():
    def mean_classes(alpha):
        s = split.dirichlet(LABELS, N, alpha, np.random.default_rng(0))
        hist = s.class_histograms(LABELS, 10)
        return np.mean([np.sum(np.array(h) > 0.05 * sum(h)) for h in hist])

    assert mean_classes(0.1) < mean_classes(100.0)


def test_iid_sizes_equal():
    s = split.iid(LABELS, N, np.random.default_rng(0))
    assert max(s.sizes()) - min(s.sizes()) <= 1

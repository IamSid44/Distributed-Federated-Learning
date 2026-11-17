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


# ---- natural (writer) split -------------------------------------------------------------------

def _writers(n_writers=30, seed=0):
    """Synthetic writers with 15..60 samples each, plus two too-small ones (3 samples)."""
    rng = np.random.default_rng(seed)
    sizes = list(rng.integers(15, 61, size=n_writers)) + [3, 3]
    return np.concatenate([np.full(s, w) for w, s in enumerate(sizes)]), sizes


def test_natural_clients_own_whole_writers():
    groups, sizes = _writers()
    s = split.natural(groups, 6, 2, np.random.default_rng(0))
    assert s.n_clients == 6
    seen = []
    for ix in s.indices:
        ws = np.unique(groups[ix])
        assert len(ws) == 2
        for w in ws:  # a writer's samples are all in one client
            assert (groups[ix] == w).sum() == sizes[w]
        seen += ws.tolist()
    assert len(set(seen)) == len(seen)  # no writer shared between clients
    assert all(sizes[w] >= 10 for w in seen)  # tiny writers never used


def test_natural_deterministic_by_seed():
    groups, _ = _writers()
    a = split.natural(groups, 5, 1, np.random.default_rng(3))
    b = split.natural(groups, 5, 1, np.random.default_rng(3))
    c = split.natural(groups, 5, 1, np.random.default_rng(4))
    assert a.digest() == b.digest() != c.digest()


def test_natural_too_many_clients_raises():
    groups, _ = _writers(n_writers=4)
    with pytest.raises(RuntimeError, match="needs"):
        split.natural(groups, 5, 1, np.random.default_rng(0))


def test_make_split_natural_dispatch_and_manifest():
    groups, _ = _writers()
    labels = np.arange(len(groups)) % 7
    s = split.make_split({"kind": "natural", "writers_per_client": 1}, labels, 8, np.random.default_rng(0), groups)
    m = s.manifest(labels, 7)
    assert m["kind"] == "natural" and m["n_clients"] == 8 and len(m["sha256"]) == 64
    with pytest.raises(ValueError):
        split.make_split({"kind": "natural"}, labels, 8, np.random.default_rng(0))


def test_quantity_many_clients_still_a_partition():
    # Dir(0.5) over 100 clients: flooring tiny shares up to min_size used to overshoot and raise.
    labels = np.repeat(np.arange(10), 5000)
    for seed in range(6):
        s = split.quantity(labels, 100, 0.5, np.random.default_rng(seed))
        assert _is_partition(s, len(labels))
        assert min(s.sizes()) >= 10

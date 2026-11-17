"""Gossip topologies: degrees, Metropolis mixing and spectral gap (E14)."""

import numpy as np
import pytest

from dfl.gossip import topology as T


@pytest.mark.parametrize("kind", T.KINDS)
@pytest.mark.parametrize("n", [2, 5, 16, 30, 64])
def test_metropolis_is_symmetric_doubly_stochastic(kind, n):
    adj = T.build(kind, n, degree=4, seed=1)
    assert (adj == adj.T).all() and not adj.diagonal().any()
    assert T.connected(adj)
    w = T.mixing(adj)
    assert np.allclose(w, w.T)
    assert np.allclose(w.sum(axis=0), 1) and np.allclose(w.sum(axis=1), 1)
    assert (w >= -1e-12).all()


def test_mixing_over_alive_subgraph_and_unreachable():
    adj = T.build("exponential", 16)
    alive = np.ones(16, dtype=bool)
    alive[[3, 7]] = False
    w = T.mixing(adj, alive)
    assert np.allclose(w, w.T) and np.allclose(w.sum(axis=1), 1)
    assert w[3, 3] == 1.0 and w[3].sum() == 1.0 and w[:, 7].sum() == 1.0  # dead nodes are isolated
    full = T.mixing(adj)
    d = T.drop_unreachable(full, ~alive)
    assert np.allclose(d, d.T) and np.allclose(d.sum(axis=1), 1) and np.allclose(d.sum(axis=0), 1)
    assert d[3, 3] == 1.0 and d[0, 3] == 0.0


def test_degrees():
    assert (T.build("ring", 10).sum(1) == 2).all()
    assert (T.build("torus", 16).sum(1) == 4).all()
    assert T.torus_shape(64) == (8, 8)
    for n, d in [(16, 4), (64, 4), (31, 4), (20, 3)]:
        adj = T.build("regular", n, degree=d, seed=3)
        assert (adj.sum(1) == d).all() and T.connected(adj)
    assert (T.build("exponential", 16).sum(1) == 7).all()  # +-1, +-2, +-4, 8
    assert (T.build("complete", 9).sum(1) == 8).all()


def test_random_regular_is_seeded():
    a = T.build("regular", 32, degree=4, seed=5)
    assert (a == T.build("regular", 32, degree=4, seed=5)).all()
    assert (a != T.build("regular", 32, degree=4, seed=6)).any()


@pytest.mark.parametrize("n", [16, 64])
def test_spectral_gap_ordering(n):
    gap = {k: T.spectral_gap(T.mixing(T.build(k, n, degree=4, seed=0))) for k in T.KINDS}
    assert gap["complete"] > gap["exponential"] > gap["ring"] > 0
    assert gap["torus"] > gap["ring"] and gap["regular"] > gap["ring"]
    assert gap["complete"] == pytest.approx(1.0)


def test_metropolis_weights_and_known_gaps():
    # ported from the deploy-mode branch's dfl.gossip.graphs tests: exact weights, ring < torus < complete
    w = T.mixing(T.build("ring", 16))
    assert w[0, 1] == pytest.approx(1 / 3) and w[0, 0] == pytest.approx(1 / 3) and w[0, 2] == 0.0
    w = T.mixing(T.build("torus", 16))
    assert w[0, 1] == pytest.approx(1 / 5) and w[0, 0] == pytest.approx(1 / 5)
    gaps = [T.spectral_gap(T.mixing(T.build(k, 16, degree=4, seed=0))) for k in ("ring", "torus", "complete")]
    assert gaps[0] < gaps[1] < gaps[2]
    # ring of n with weights 1/3: lambda_2 = 1/3 + 2/3 cos(2 pi / n)
    assert gaps[0] == pytest.approx(1 - (1 / 3 + 2 / 3 * np.cos(2 * np.pi / 16)))


def test_spectral_gap_of_disconnected_alive_subgraph_is_zero():
    adj = T.build("ring", 10)
    alive = np.ones(10, dtype=bool)
    alive[[0, 5]] = False  # cuts the ring into two arcs
    assert T.spectral_gap(T.mixing(adj, alive), alive) == pytest.approx(0.0, abs=1e-9)


def test_rewire_rebuilds_over_survivors():
    topo = T.Topology("ring", 10)
    alive = np.ones(10, dtype=bool)
    alive[[0, 5]] = False
    adj = topo.graph(alive)
    assert T.connected(adj, alive)
    assert (adj.sum(1)[alive] == 2).all() and not adj[~alive].any()
    induced = T.Topology("ring", 10, rewire=False).graph(alive)
    assert not T.connected(induced, alive)

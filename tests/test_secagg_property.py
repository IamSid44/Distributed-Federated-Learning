"""Property tests for secure aggregation (checkers C7 and C8 as properties).

* the masked sum, mod 2^32, equals the plain sum of the survivors' quantized inputs, so the
  dequantized result equals the sum of the individually dequantized inputs exactly, for classic
  Bonawitz and SecAgg+ (neighbours from graph.neighbourhoods), for random group sizes and random
  dropouts before the masked input;
* whatever order (and from whichever leader) unmask requests arrive, a client never reveals both
  share types for one peer.
"""

import numpy as np
import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from dfl.secagg.graph import neighbourhoods, plus_degree, plus_threshold, unmask_feasible
from dfl.secagg.protocol import (
    RevealRefused,
    RevealStore,
    SecAggAbort,
    SecAggClient,
    SecAggServer,
    dequantize,
    quantize,
)

SCALE_BITS = 16
PROP = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _ids(n: int) -> list[str]:
    return [f"c{i:02d}" for i in range(n)]


def drive(n: int, t: int, drop_input: set[str], seed: int, graph: dict[str, list[str]] | None, d: int = 12):
    """One group through rounds 0-2 with real float inputs, quantized as the clients do.
    Returns (server, clients, quantized inputs by client, S, D)."""
    ids = _ids(n)
    r = np.random.default_rng(seed)
    xs = {c: r.normal(0.0, 1.0, d) for c in ids}
    qs = {c: quantize(xs[c], SCALE_BITS, n, r)[0] for c in ids}
    clients = {c: SecAggClient(c, 5, 0, t, neighbours=None if graph is None else graph[c]) for c in ids}
    srv = SecAggServer(5, 0, t, neighbours=graph)
    for c in ids:
        srv.add_keys(c, *clients[c].advertise())
    srv.close_keys()
    for c in ids:
        srv.add_shares(c, clients[c].share_keys(srv.roster_for(c)))
    mail = srv.close_shares()
    for c in srv.u2:
        y = clients[c].masked_input(mail.get(c, {}), qs[c])
        if c not in drop_input:
            srv.add_input(c, y)
    return srv, clients, qs, ids


def check_sum(srv, clients, qs, S, D):
    responses = {c: clients[c].unmask(S, D) for c in S}
    secure = srv.unmask(S, D, responses)
    plain = np.zeros_like(next(iter(qs.values())))
    for c in S:
        plain += qs[c]  # uint32 wraps: the plain sum mod 2^32
    assert np.array_equal(secure, plain)
    # dequantized equals the sum of the individually dequantized inputs, bit for bit (every term is
    # an integer multiple of 2^-16 below 2^15 in magnitude, so float64 addition is exact)
    expected = np.zeros(plain.size, dtype=np.float64)
    for c in S:
        expected += dequantize(qs[c], SCALE_BITS)
    assert np.array_equal(dequantize(secure, SCALE_BITS), expected)


@st.composite
def classic_case(draw):
    n = draw(st.integers(3, 12))
    t = draw(st.integers(2, n))
    drops = draw(st.sets(st.integers(0, n - 1), max_size=n - t))  # survivors >= t
    return n, t, {_ids(n)[i] for i in drops}, draw(st.integers(0, 2**16))


@PROP
@given(classic_case())
def test_classic_masked_sum_equals_plain_sum_under_random_dropouts(case):
    n, t, drops, seed = case
    srv, clients, qs, _ = drive(n, t, drops, seed, graph=None)
    S, D = srv.survivor_sets()
    assert sorted(S) == sorted(set(_ids(n)) - drops) and sorted(D) == sorted(drops)
    check_sum(srv, clients, qs, S, D)


@st.composite
def plus_case(draw):
    n = draw(st.integers(3, 12))
    degree = draw(st.sampled_from([0, 2, 4, 6]))
    t_frac = draw(st.sampled_from([0.3, 0.5, 0.75]))
    k = plus_degree(n, degree)
    few = draw(st.booleans())  # mostly small dropout sets, so the feasible branch is well covered
    drops = draw(st.sets(st.integers(0, n - 1), max_size=min(2, n - 2) if few else n - 2))
    return n, k, t_frac, {_ids(n)[i] for i in drops}, draw(st.integers(0, 2**16))


@PROP
@given(plus_case())
def test_secagg_plus_masked_sum_equals_plain_sum_when_unmasking_is_feasible(case):
    n, k, t_frac, drops, seed = case
    ids = _ids(n)
    t = plus_threshold(k, t_frac)
    graph = neighbourhoods(seed, 5, 0, ids, k)
    srv, clients, qs, _ = drive(n, t, drops, seed, graph)
    survivors = sorted(set(ids) - drops)
    feasible = len(survivors) >= t and unmask_feasible(graph, survivors, sorted(drops), t) is None
    event(f"feasible={feasible}, dropped={'some' if drops else 'none'}")
    if not feasible:
        # too many neighbours lost: the leader must abort rather than release a partial or wrong sum
        with pytest.raises(SecAggAbort):
            S, D = srv.survivor_sets()
            check_sum(srv, clients, qs, S, D)
        return
    S, D = srv.survivor_sets()
    assert S == survivors
    check_sum(srv, clients, qs, S, D)


@PROP
@given(st.integers(3, 12), st.integers(0, 2**16))
def test_secagg_plus_shares_stay_inside_the_neighbourhood(n, seed):
    ids = _ids(n)
    k = plus_degree(n, 2)
    graph = neighbourhoods(seed, 5, 0, ids, k)
    srv, clients, qs, _ = drive(n, plus_threshold(k, 0.5), set(), seed, graph)
    for c, cl in clients.items():
        assert set(cl.held) == {c, *graph[c]}
    S, D = srv.survivor_sets()
    check_sum(srv, clients, qs, S, D)


# ---------------------------------------------------------------- reveal rule (C7)
requests = st.lists(st.tuples(st.integers(0, 2), st.sampled_from(["c0", "c1", "c2", "c3"]),
                              st.sampled_from(["b", "s"])), min_size=1, max_size=60)


@PROP
@given(reqs=requests, restart_midway=st.booleans())
def test_reveal_store_never_releases_both_types_for_one_peer(reqs, restart_midway, tmp_path_factory):
    path = tmp_path_factory.mktemp("rs") / "reveals.json"
    store = RevealStore(path)
    first: dict[tuple[int, str], str] = {}
    for i, (rnd, peer, kind) in enumerate(reqs):
        if restart_midway and i == len(reqs) // 2:
            store = RevealStore(path)  # client process restarted; state comes back from disk
        want_refused = first.get((rnd, peer), kind) != kind
        try:
            store.check(rnd, peer, kind)
            granted = True
            store.record(rnd, [(peer, kind)])
        except RevealRefused:
            granted = False
        assert granted == (not want_refused)
        if granted:
            first.setdefault((rnd, peer), kind)
    # the persisted record holds exactly one type per (round, peer), the first one granted
    assert RevealStore(path).revealed == {f"{r}:{p}": k for (r, p), k in first.items()}


@st.composite
def unmask_requests(draw, ids):
    out = []
    for _ in range(draw(st.integers(1, 8))):
        S = draw(st.sets(st.sampled_from(ids), min_size=1))
        D = draw(st.sets(st.sampled_from(ids)))
        out.append((sorted(S), sorted(D - S) if draw(st.booleans()) else sorted(D)))
    return out


@PROP
@given(st.data(), st.sampled_from(["classic", "plus"]))
def test_client_never_reveals_both_share_types_under_random_leader_requests(data, mode):
    n = 6
    ids = _ids(n)
    if mode == "plus":
        k = plus_degree(n, 2)
        graph, t = neighbourhoods(3, 5, 0, ids, k), plus_threshold(k, 0.5)
    else:
        graph, t = None, 3
    _srv, clients, _qs, _ = drive(n, t, set(), 3, graph)
    me = clients[data.draw(st.sampled_from(ids))]
    b_peers, s_peers = set(), set()
    for S, D in data.draw(unmask_requests(ids)):
        try:
            bs, ss = me.unmask(S, D)
        except RevealRefused:
            continue
        b_peers |= set(bs)
        s_peers |= set(ss)
        if graph is not None:
            assert set(bs) | set(ss) <= {me.client_id, *graph[me.client_id]}
        assert not set(bs) & set(ss)
    assert not b_peers & s_peers  # across the whole session, whichever leader asked
    kinds = {}
    for key, kind in me.store.revealed.items():
        kinds.setdefault(key, set()).add(kind)
    assert all(len(v) == 1 for v in kinds.values())

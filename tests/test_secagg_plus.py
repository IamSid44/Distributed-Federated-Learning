"""SecAgg+ (Bell et al. 2020): the seeded Harary graph, and the protocol restricted to it.
The masked sum must still equal the plain sum exactly under dropouts in every phase, and
clients must refuse rosters, shares and unmask requests that do not fit the logged graph."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from dfl.common.seeds import rng
from dfl.coordinator.secagg_leader import SecAggLeaderMixin, make_groups, neighbours_for
from dfl.proto import fl_pb2 as pb
from dfl.secagg.graph import harary, neighbourhoods, plus_degree, plus_threshold, unmask_feasible
from dfl.secagg.protocol import (
    NeighbourMismatch,
    RevealRefused,
    SecAggAbort,
    SecAggClient,
    SecAggServer,
)


# ---------------------------------------------------------------- graph
def test_degree_and_threshold_rules():
    assert plus_degree(1000) == 20 and plus_degree(100) == 14 and plus_degree(64) == 12
    assert plus_degree(5) == 4 and plus_degree(2) == 1  # complete when 2*ceil(log2 n) >= n - 1
    assert plus_degree(50, 7) == 6  # odd degree rounded down to even
    assert plus_threshold(20, 0.5) == 11 and plus_threshold(4, 0.5) == 3
    assert plus_threshold(1, 0.5) == 2 and plus_threshold(10, 1.0) == 11


@pytest.mark.parametrize("n,k", [(10, 4), (50, 6), (101, 14), (1000, 20), (7, 6), (8, 7)])
def test_harary_regular_symmetric(n, k):
    members = [f"c{i:04d}" for i in range(n)]
    g = neighbourhoods(5, 3, 0, members, k)
    assert sorted(g) == members
    for m, nb in g.items():
        assert len(nb) == k and m not in nb and nb == sorted(nb)
        for x in nb:
            assert m in g[x]


def test_graph_is_deterministic_and_seeded():
    members = [f"c{i}" for i in range(40)]
    a = neighbourhoods(1, 7, 2, members, 8)
    assert a == neighbourhoods(1, 7, 2, list(reversed(members)), 8)  # member order is irrelevant
    assert a != neighbourhoods(2, 7, 2, members, 8)
    assert a != neighbourhoods(1, 8, 2, members, 8)
    assert a != neighbourhoods(1, 7, 3, members, 8)
    assert harary(members, 8, rng(1, "secagg_graph", 7, 2)) == a


def test_graph_connected():
    members = [f"c{i}" for i in range(200)]
    g = neighbourhoods(0, 0, 0, members, plus_degree(200))
    seen, todo = {members[0]}, [members[0]]
    while todo:
        for x in g[todo.pop()]:
            if x not in seen:
                seen.add(x)
                todo.append(x)
    assert len(seen) == 200


def test_make_groups_plus_sets_degree_and_threshold():
    cohort = [f"c{i:03d}" for i in range(60)]
    groups = make_groups(cohort, 30, 0.667, np.random.default_rng(0), plus=(0, 0.5))
    for g in groups:
        assert g.degree == plus_degree(30) == 10 and g.threshold == plus_threshold(10, 0.5) == 6
    classic = make_groups(cohort, 30, 0.667, np.random.default_rng(0))
    assert all(g.degree == 0 and g.threshold == 21 for g in classic)


# ---------------------------------------------------------------- protocol
def run_plus(n=20, k=6, t_frac=0.5, d=33, drop_keys=(), drop_shares=(), drop_input=(), drop_unmask=(),
             seed=0):
    """One SecAgg+ group through all four rounds; returns (secure sum, plain sum, S, D, clients, graph)."""
    r = np.random.default_rng(seed)
    ids = [f"c{i:03d}" for i in range(n)]
    k = plus_degree(n, k)
    t = plus_threshold(k, t_frac)
    graph = neighbourhoods(seed, 4, 1, ids, k)
    xs = {c: r.integers(0, 2**32, d, dtype=np.uint64).astype(np.uint32) for c in ids}
    clients = {c: SecAggClient(c, 4, 1, t, neighbours=graph[c]) for c in ids}
    for c in ids:
        clients[c].check_graph(seed, ids, k, t_frac)
    srv = SecAggServer(4, 1, t, neighbours=graph)
    for c in ids:
        if c not in drop_keys:
            srv.add_keys(c, *clients[c].advertise())
    srv.close_keys()
    for c in sorted(srv.roster):
        if c in drop_shares:
            continue
        try:
            srv.add_shares(c, clients[c].share_keys(srv.roster_for(c)))
        except SecAggAbort:
            pass  # too few neighbours left in U1: this client cannot take part
    mail = srv.close_shares()
    for c in srv.u2:
        try:
            y = clients[c].masked_input(mail.get(c, {}), xs[c])
        except SecAggAbort:
            continue  # too few neighbours in U2: it never uploads, so it is a dropout
        if c not in drop_input:
            srv.add_input(c, y)
    S, D = srv.survivor_sets()
    responses = {c: clients[c].unmask(S, D) for c in S if c not in drop_unmask}
    secure = srv.unmask(S, D, responses)
    plain = np.zeros(d, dtype=np.uint32)
    for c in S:
        plain += xs[c]
    return secure, plain, S, D, clients, graph


def test_plus_no_dropouts_and_sparse_traffic():
    secure, plain, S, D, clients, graph = run_plus(n=30, k=6)
    assert np.array_equal(secure, plain) and len(S) == 30 and D == []
    for c, cl in clients.items():
        assert set(cl.held) == {c, *graph[c]}  # shares only from the neighbourhood


@pytest.mark.parametrize("phase", ["drop_keys", "drop_shares", "drop_input", "drop_unmask"])
def test_plus_dropouts_in_every_phase(phase):
    secure, plain, S, D, *_ = run_plus(n=24, k=8, **{phase: ("c003", "c017")})
    assert np.array_equal(secure, plain)
    if phase == "drop_input":
        assert D == ["c003", "c017"]


def test_plus_matches_classic_on_complete_graph():
    # k >= n - 1: SecAgg+ degenerates to classic Bonawitz with every member a neighbour.
    secure, plain, S, *_ = run_plus(n=6, k=0, drop_input=("c002",))
    assert np.array_equal(secure, plain) and len(S) == 5


@st.composite
def plus_cases(draw):
    n = draw(st.integers(4, 40))
    k = draw(st.sampled_from([0, 2, 4, 6, 8]))
    t_frac = draw(st.sampled_from([0.3, 0.5, 0.7]))
    ids = [f"c{i:03d}" for i in range(n)]
    budget = draw(st.integers(0, max(0, n // 4)))
    picks = draw(st.lists(st.sampled_from(ids), min_size=budget, max_size=budget, unique=True))
    phases = draw(st.lists(st.sampled_from(["drop_keys", "drop_shares", "drop_input", "drop_unmask"]),
                           min_size=len(picks), max_size=len(picks)))
    drops: dict[str, list[str]] = {}
    for c, p in zip(picks, phases, strict=True):
        drops.setdefault(p, []).append(c)
    return n, k, t_frac, draw(st.integers(0, 2**16)), drops


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(plus_cases())
def test_plus_masked_sum_equals_plain_sum(case):
    """Whenever SecAgg+ completes, the result is exact; when the dropouts leave some
    neighbourhood below t, the server aborts rather than return a wrong sum (and an honest
    server never sends a request a client must refuse)."""
    n, k, t_frac, seed, drops = case
    try:
        secure, plain, *_ = run_plus(n=n, k=k, t_frac=t_frac, d=17, seed=seed, **drops)
    except SecAggAbort:
        return
    assert np.array_equal(secure, plain)


@settings(max_examples=30, deadline=None)
@given(st.integers(8, 40), st.sampled_from([2, 4, 6]), st.integers(0, 1000))
def test_plus_within_threshold_always_completes(n, k, seed):
    """A single input dropout never breaks a graph with t_frac = 0.5: every neighbourhood keeps
    k - 1 + 1 >= t members and the dropout keeps k >= t surviving neighbours."""
    ids = [f"c{i:03d}" for i in range(n)]
    drop = ids[seed % n]
    secure, plain, S, D, *_ = run_plus(n=n, k=k, d=9, seed=seed, drop_input=(drop,))
    assert np.array_equal(secure, plain) and D == [drop]


def test_plus_aborts_below_neighbourhood_threshold():
    # Drop c's whole neighbourhood but one: c's b (or s_sk) cannot be rebuilt.
    ids = [f"c{i:03d}" for i in range(20)]
    graph = neighbourhoods(0, 4, 1, ids, 6)
    victim = "c005"
    gone = tuple(graph[victim][:4])  # t = 4 with k = 6: victim keeps 2 neighbours + itself = 3
    with pytest.raises(SecAggAbort, match="surviving neighbours"):
        run_plus(n=20, k=6, drop_input=gone)
    assert unmask_feasible(graph, [c for c in ids if c not in gone], list(gone), 4) is not None
    assert unmask_feasible(graph, ids, [], 4) is None


def test_client_refuses_unmask_below_threshold():
    *_, S, D, clients, graph = run_plus(n=20, k=6)
    c = S[0]
    keep = [c, *graph[c][:2]]  # only 3 of the neighbourhood survive, t = 4
    others = [x for x in S if x not in graph[c] and x != c]
    with pytest.raises(RevealRefused, match="< t = 4"):
        clients[c].unmask(keep + others, [x for x in graph[c] if x not in keep])


def test_client_reveals_only_neighbourhood():
    *_, S, D, clients, graph = run_plus(n=20, k=6, drop_input=("c010",))
    c = next(x for x in S if "c010" not in graph[x])
    b, s = clients[c].unmask(S, D)  # asked again with the same sets: idempotent
    assert set(b) == {c, *graph[c]} and s == {}
    nb = next(x for x in graph["c010"] if x in S)  # a neighbour of the dropout
    b, s = clients[nb].unmask(S, D)
    assert set(s) == {"c010"} and "c010" not in b


def test_client_refuses_neighbourhood_mismatch():
    ids = [f"c{i:03d}" for i in range(16)]
    k, t = plus_degree(16, 4), plus_threshold(4, 0.5)
    graph = neighbourhoods(9, 2, 0, ids, k)
    cid = "c000"
    wrong = sorted(set(ids) - {cid, *graph[cid]})[:k]
    # The leader names neighbours the logged graph does not imply.
    with pytest.raises(NeighbourMismatch):
        SecAggClient(cid, 2, 0, t, neighbours=wrong).check_graph(9, ids, k, 0.5)
    # ... or a threshold lower than the config allows.
    with pytest.raises(NeighbourMismatch):
        SecAggClient(cid, 2, 0, t - 1, neighbours=graph[cid]).check_graph(9, ids, k, 0.5)
    # ... or no neighbours at all (complete graph) when SecAgg+ is on.
    with pytest.raises(NeighbourMismatch):
        SecAggClient(cid, 2, 0, t).check_graph(9, ids, k, 0.5)
    SecAggClient(cid, 2, 0, t, neighbours=graph[cid]).check_graph(9, ids, k, 0.5)

    # A roster or a share from a non-neighbour is refused.
    clients = {c: SecAggClient(c, 2, 0, t, neighbours=graph[c]) for c in ids}
    keys = {c: cl.advertise() for c, cl in clients.items()}
    with pytest.raises(NeighbourMismatch):
        clients[cid].share_keys(keys)  # the full roster, not the neighbourhood
    hood = {c: keys[c] for c in [cid, *graph[cid]]}
    clients[cid].share_keys(hood)
    stranger = wrong[0]
    cts = clients[stranger].share_keys({c: keys[c] for c in [stranger, *graph[stranger]]})
    with pytest.raises(NeighbourMismatch):
        clients[cid].masked_input({stranger: b"\0" * 32}, np.zeros(3, dtype=np.uint32))
    assert cid not in cts


# ---------------------------------------------------------------- leader
class _Leader(SecAggLeaderMixin):
    """Just enough of a Coordinator for the SecAgg+ leader paths."""

    def __init__(self, plus: bool):
        self.cfg = {"secagg": {"scale_bits": 16, "unmask_timeout_s": 0.05,
                               "plus": {"enabled": plus, "degree": 0, "t_frac": 0.5}}}
        self.seed = 11
        self.sent, self.events = [], []
        self.sm = SimpleNamespace(applied_index=0)

    def _fence(self, round_id):
        return pb.Fence(term=1, round_id=round_id)

    def _send(self, ids, ev):
        self.sent.append((list(ids), ev))

    def _event(self, event, **kw):
        self.events.append((event, kw))

    async def _failpoint(self, round_id, point):
        return None


def _round(members, survivors, dropouts, t):
    return SimpleNamespace(round_id=3, phase=SimpleNamespace(value="survivors_committed"),
                           groups={0: {"members": members, "threshold": t, "key_holders": members,
                                       "roster_hash": "", "survivors": survivors, "dropouts": dropouts}})


def test_leader_neighbours_for_matches_client_recomputation():
    ids = [f"c{i:03d}" for i in range(40)]
    k = plus_degree(40)
    r = _round(ids, ids, [], plus_threshold(k, 0.5))
    lead = _Leader(plus=True)
    nb = lead.neighbours_for(r, 0, "c007")
    assert nb == neighbours_for(lead, r, 0, "c007") == neighbourhoods(11, 3, 0, ids, k)["c007"]
    assert len(nb) == k
    SecAggClient("c007", 3, 0, plus_threshold(k, 0.5), neighbours=nb).check_graph(11, ids, 0, 0.5)
    assert list(lead._sa_params(r, 0, "c007").neighbours) == nb
    assert _Leader(plus=False).neighbours_for(r, 0, "c007") == []


def test_leader_fails_group_before_unmask_when_below_threshold():
    ids = [f"c{i:03d}" for i in range(20)]
    k = plus_degree(20)  # 10, t = 6
    t = plus_threshold(k, 0.5)
    graph = neighbourhoods(11, 3, 0, ids, k)
    gone = graph["c004"][:6]  # c004 keeps 4 neighbours + itself = 5 < 6
    S = [c for c in ids if c not in gone]
    lead = _Leader(plus=True)
    out = asyncio.run(lead._secagg_unmask(_round(ids, S, sorted(gone), t)))
    assert out == [] and lead.sent == []  # nobody was asked to reveal anything
    assert [e for e, _ in lead.events] == ["group_failed"]
    assert lead.events[0][1]["unmask_sent"] is False

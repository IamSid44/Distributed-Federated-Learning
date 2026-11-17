"""SecAgg+ masking graphs (Bell et al., CCS 2020).

Classic SecAgg has every member share keys and pairwise masks with every other member, so
each client does O(n) work and sends O(n) shares. SecAgg+ replaces the complete graph by a
sparse random k-regular graph with k = O(log n): a client shares and masks only with its k
neighbours, and the server reconstructs each secret from t of the k+1 shares in that
client's neighbourhood (the neighbours plus itself).

The graph is a Harary graph H_{k,n} (vertex v joined to v +- 1, ..., v +- k/2 mod n) with the
sorted members placed on its vertices by a random permutation drawn from
rng(seed, "secagg_graph", round_id, group_id). The log stores only Group.degree; the leader and
every client recompute the same graph from (seed, round_id, group_id, sorted members, degree),
so a client can check that the neighbours the leader names are the ones the log implies.
"""

from __future__ import annotations

import math

from dfl.common.seeds import rng


def plus_degree(n: int, degree: int = 0) -> int:
    """Effective degree for a group of n: `degree`, or 2*ceil(log2 n) when 0, capped at n - 1
    (where the graph becomes complete). Below n - 1 it is even, as H_{k,n} needs here."""
    if n <= 1:
        return 0
    k = int(degree) if degree else 2 * math.ceil(math.log2(n))
    if k >= n - 1:
        return n - 1
    return max(2, k - (k % 2))


def plus_threshold(k: int, t_frac: float) -> int:
    """Shamir threshold within a neighbourhood of k + 1 (the neighbours and the client itself):
    t = max(2, ceil(t_frac * k) + 1), capped at k + 1."""
    return min(k + 1, max(2, math.ceil(t_frac * k) + 1))


def harary(members: list[str], k: int, r) -> dict[str, list[str]]:
    """Neighbourhoods (excluding self, sorted) of a randomly relabelled H_{k,n}.
    k >= n - 1 gives the complete graph."""
    order = sorted(members)
    n = len(order)
    perm = [order[i] for i in r.permutation(n)]
    if k >= n - 1:
        return {m: [x for x in order if x != m] for m in order}
    if k % 2:
        raise ValueError(f"H_(k,n) with k < n - 1 needs an even k, got {k}")
    out: dict[str, set[str]] = {m: set() for m in order}
    for v in range(n):
        for off in range(1, k // 2 + 1):
            a, b = perm[v], perm[(v + off) % n]
            out[a].add(b)
            out[b].add(a)
    return {m: sorted(nb) for m, nb in out.items()}


def neighbourhoods(seed: int, round_id: int, group_id: int, members: list[str],
                   degree: int) -> dict[str, list[str]]:
    """The group's masking graph; `degree` is the logged Group.degree (already effective)."""
    return harary(members, int(degree), rng(seed, "secagg_graph", round_id, group_id))


def unmask_feasible(nbrs: dict[str, list[str]], survivors: list[str], dropouts: list[str],
                    t: int) -> str | None:
    """None if the server can rebuild every needed secret from survivors' shares: each
    survivor's b from |N(i) & S| + 1 >= t shares, each dropout's s_sk from |N(j) & S| >= t.
    Otherwise the reason it cannot."""
    S = set(survivors)
    for i in sorted(S):
        if len(S.intersection(nbrs.get(i, ()))) + 1 < t:
            return f"survivor {i}: {len(S.intersection(nbrs.get(i, ())))} surviving neighbours + self < t = {t}"
    for j in sorted(dropouts):
        if len(S.intersection(nbrs.get(j, ()))) < t:
            return f"dropout {j}: {len(S.intersection(nbrs.get(j, ())))} surviving neighbours < t = {t}"
    return None

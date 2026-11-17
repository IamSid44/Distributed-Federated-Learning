"""Communication graphs for decentralized learning, Metropolis-Hastings mixing, spectral gap.

Topologies over n nodes (adjacency is symmetric, no self-loops):
  ring         i ~ i +- 1                                  degree 2
  torus        r x c grid with wrap-around, r the largest divisor of n <= sqrt(n)   degree 4
  regular      random d-regular graph (seeded), connected   degree d
  exponential  i ~ i +- 2^k for 2^k < n                     degree ~ 2 log2 n
  complete     everyone                                     degree n - 1

Mixing matrix (Xiao and Boyd 2004): W_ij = 1 / (1 + max(d_i, d_j)) on edges, W_ii = 1 - sum_j W_ij.
It is symmetric and doubly stochastic for any undirected graph, so gossip preserves the average.
The spectral gap 1 - max(|lambda_2|, |lambda_n|) sets the consensus rate: the disagreement shrinks
by about that factor per mixing step (Boyd et al. 2006).

Churn: `mixing(adj, alive)` uses the subgraph induced by alive nodes; dead nodes keep W_ii = 1 and
take no part. `Topology.graph(alive)` instead rewires: it rebuilds the same kind of graph over the
alive nodes in id order (what an overlay maintained by SWIM membership does), so a ring stays a ring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KINDS = ("ring", "torus", "regular", "exponential", "complete")


def ring(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=bool)
    if n < 2:
        return a
    i = np.arange(n)
    a[i, (i + 1) % n] = a[(i + 1) % n, i] = True
    np.fill_diagonal(a, False)
    return a


def torus_shape(n: int) -> tuple[int, int]:
    r = max(d for d in range(1, math.isqrt(n) + 1) if n % d == 0)
    return r, n // r


def torus(n: int) -> np.ndarray:
    r, c = torus_shape(n)
    return ring(n) if r == 1 else _grid_wrap(r, c)  # n prime: a 1 x n torus is a ring


def _grid_wrap(r: int, c: int) -> np.ndarray:
    n = r * c
    a = np.zeros((n, n), dtype=bool)
    for y in range(r):
        for x in range(c):
            i = y * c + x
            for j in (y * c + (x + 1) % c, ((y + 1) % r) * c + x):
                if j != i:
                    a[i, j] = a[j, i] = True
    return a


def exponential(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=bool)
    k = 1
    while k < n:
        for i in range(n):
            a[i, (i + k) % n] = a[(i + k) % n, i] = True
        k *= 2
    np.fill_diagonal(a, False)
    return a


def complete(n: int) -> np.ndarray:
    a = np.ones((n, n), dtype=bool)
    np.fill_diagonal(a, False)
    return a


def circulant(n: int, d: int) -> np.ndarray:
    """A d-regular ring lattice: offsets +-1 .. +-d/2, plus n/2 when d is odd."""
    a = np.zeros((n, n), dtype=bool)
    for k in range(1, d // 2 + 1):
        for i in range(n):
            a[i, (i + k) % n] = a[(i + k) % n, i] = True
    if d % 2:
        for i in range(n):
            a[i, (i + n // 2) % n] = a[(i + n // 2) % n, i] = True
    return a


def random_regular(n: int, d: int, rng: np.random.Generator, swaps_per_edge: int = 10,
                   max_tries: int = 50) -> np.ndarray:
    """Uniform-ish random d-regular graph: start from a ring lattice, then randomize it with
    degree-preserving double-edge swaps (ab, cd -> ac, bd), rejecting swaps that would create a
    loop or a multi-edge. Redraws if the result is disconnected."""
    if not 0 <= d < n or (n * d) % 2:
        raise ValueError(f"no simple {d}-regular graph on {n} nodes")
    if d >= n - 1:
        return complete(n)
    for _ in range(max_tries):
        a = circulant(n, d)
        edges = [tuple(e) for e in np.argwhere(np.triu(a))]
        for _ in range(swaps_per_edge * len(edges)):
            e1, e2 = rng.integers(len(edges), size=2)
            if e1 == e2:
                continue
            (p, q), (r, s) = edges[e1], edges[e2]
            if rng.random() < 0.5:
                r, s = s, r
            if len({p, q, r, s}) < 4 or a[p, r] or a[q, s]:
                continue
            a[p, q] = a[q, p] = a[r, s] = a[s, r] = False
            a[p, r] = a[r, p] = a[q, s] = a[s, q] = True
            edges[e1], edges[e2] = (p, r), (q, s)
        if connected(a):
            return a
    raise RuntimeError(f"could not draw a connected {d}-regular graph on {n} nodes")


def build(kind: str, n: int, degree: int = 4, seed: int = 0) -> np.ndarray:
    if n < 1:
        raise ValueError("need at least one node")
    if kind == "ring":
        return ring(n)
    if kind == "torus":
        return torus(n)
    if kind == "regular":
        from dfl.common.seeds import rng

        d = min(degree, n - 1)
        if (n * d) % 2:
            d -= 1  # n odd and d odd: no d-regular graph exists
        return random_regular(n, d, rng(seed, "regular_graph", n, d))
    if kind == "exponential":
        return exponential(n)
    if kind == "complete":
        return complete(n)
    raise KeyError(f"unknown topology {kind!r}; known: {KINDS}")


def connected(adj: np.ndarray, nodes: np.ndarray | None = None) -> bool:
    """Is the subgraph induced by `nodes` (default: all) connected?"""
    idx = np.arange(len(adj)) if nodes is None else np.flatnonzero(nodes)
    if len(idx) <= 1:
        return True
    sub = adj[np.ix_(idx, idx)]
    seen = np.zeros(len(idx), dtype=bool)
    stack = [0]
    seen[0] = True
    while stack:
        i = stack.pop()
        for j in np.flatnonzero(sub[i] & ~seen):
            seen[j] = True
            stack.append(int(j))
    return bool(seen.all())


def mixing(adj: np.ndarray, alive: np.ndarray | None = None) -> np.ndarray:
    """Metropolis-Hastings weights over the subgraph induced by alive nodes."""
    n = len(adj)
    alive = np.ones(n, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
    a = adj & alive[:, None] & alive[None, :]
    np.fill_diagonal(a, False)
    deg = a.sum(axis=1)
    w = np.where(a, 1.0 / (1.0 + np.maximum(deg[:, None], deg[None, :])), 0.0)
    w[np.diag_indices(n)] = 1.0 - w.sum(axis=1)
    return w


def drop_unreachable(w: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Mixing when some nodes in W are down but not yet detected: an exchange with a down node
    times out, so each live node keeps that weight on itself. Still symmetric, doubly stochastic."""
    w = w.copy()
    down = np.asarray(down, dtype=bool)
    lost = w[:, down].copy()
    lost[down] = 0.0
    w[:, down] = 0.0
    w[down, :] = 0.0
    w[np.diag_indices(len(w))] += lost.sum(axis=1)
    w[down, down] = 1.0
    return w


def spectral_gap(w: np.ndarray, alive: np.ndarray | None = None) -> float:
    """1 - second largest eigenvalue modulus of W restricted to alive nodes (0 if disconnected)."""
    if alive is not None:
        idx = np.flatnonzero(alive)
        w = w[np.ix_(idx, idx)]
    if len(w) <= 1:
        return 1.0
    ev = np.sort(np.abs(np.linalg.eigvalsh((w + w.T) / 2)))[::-1]
    return float(max(0.0, 1.0 - ev[1]))


def degrees(adj: np.ndarray, alive: np.ndarray | None = None) -> np.ndarray:
    if alive is None:
        return adj.sum(axis=1)
    alive = np.asarray(alive, dtype=bool)
    return (adj & alive[None, :]).sum(axis=1) * alive


@dataclass
class Topology:
    """A topology kind over n node slots that can be rebuilt over the alive ones."""

    kind: str
    n: int
    degree: int = 4
    seed: int = 0
    rewire: bool = True

    def graph(self, alive: np.ndarray | None = None, epoch: int = 0) -> np.ndarray:
        """Adjacency over all n slots. Without churn, the base graph. With `rewire`, the same kind
        of graph rebuilt over the alive nodes in id order; otherwise the induced subgraph."""
        if alive is None or bool(np.all(alive)) or not self.rewire:
            adj = build(self.kind, self.n, self.degree, self.seed)
            if alive is not None:
                alive = np.asarray(alive, dtype=bool)
                adj = adj & alive[:, None] & alive[None, :]
            return adj
        idx = np.flatnonzero(alive)
        sub = build(self.kind, len(idx), self.degree, self.seed * 1_000_003 + epoch)
        adj = np.zeros((self.n, self.n), dtype=bool)
        adj[np.ix_(idx, idx)] = sub
        return adj

    def mixing(self, alive: np.ndarray | None = None, epoch: int = 0) -> tuple[np.ndarray, np.ndarray]:
        adj = self.graph(alive, epoch)
        return adj, mixing(adj, alive)

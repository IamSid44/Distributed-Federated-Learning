"""Communication graphs for gossip learning and their mixing matrices.

Metropolis-Hastings weights W_ij = 1 / (1 + max(deg_i, deg_j)) for neighbours, W_ii = 1 - sum.
W is symmetric and doubly stochastic, so repeated averaging converges to the mean; how fast is
set by the spectral gap 1 - max(|lambda_2|, |lambda_n|) (Boyd et al. 2006): consensus error
shrinks roughly like (1 - gap)^t.
"""

from __future__ import annotations

import numpy as np


def ring(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=bool)
    for i in range(n):
        a[i, (i + 1) % n] = a[(i + 1) % n, i] = True
    return a


def torus(n: int) -> np.ndarray:
    r = int(round(np.sqrt(n)))
    if r * r != n:
        raise ValueError(f"torus needs a square number of nodes, got {n}")
    a = np.zeros((n, n), dtype=bool)
    for i in range(r):
        for j in range(r):
            u = i * r + j
            for v in (((i + 1) % r) * r + j, i * r + (j + 1) % r):
                a[u, v] = a[v, u] = True
    return a


def random_regular(n: int, d: int, rng: np.random.Generator, tries: int = 1000) -> np.ndarray:
    """Configuration model with restarts until the graph is simple and connected."""
    if n * d % 2:
        raise ValueError("n * d must be even")
    for _ in range(tries):
        stubs = rng.permutation(np.repeat(np.arange(n), d))
        a = np.zeros((n, n), dtype=bool)
        ok = True
        for u, v in stubs.reshape(-1, 2):
            if u == v or a[u, v]:
                ok = False
                break
            a[u, v] = a[v, u] = True
        if ok and connected(a):
            return a
    raise RuntimeError("could not draw a simple connected regular graph")


def complete(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)


def connected(a: np.ndarray) -> bool:
    seen, todo = {0}, [0]
    while todo:
        u = todo.pop()
        for v in np.flatnonzero(a[u]):
            if v not in seen:
                seen.add(int(v))
                todo.append(int(v))
    return len(seen) == len(a)


def build(kind: str, n: int, rng: np.random.Generator, degree: int = 4) -> np.ndarray:
    if kind == "ring":
        return ring(n)
    if kind == "torus":
        return torus(n)
    if kind == "random_regular":
        return random_regular(n, degree, rng)
    if kind == "complete":
        return complete(n)
    raise KeyError(f"unknown topology {kind!r}")


def metropolis(a: np.ndarray) -> np.ndarray:
    deg = a.sum(1)
    w = np.where(a, 1.0 / (1.0 + np.maximum(deg[:, None], deg[None, :])), 0.0)
    np.fill_diagonal(w, 1.0 - w.sum(1))
    return w


def spectral_gap(w: np.ndarray) -> float:
    ev = np.sort(np.abs(np.linalg.eigvalsh(w)))[::-1]
    return float(1.0 - ev[1]) if len(ev) > 1 else 1.0

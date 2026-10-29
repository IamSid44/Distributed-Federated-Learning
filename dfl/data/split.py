"""Partition a training set across clients.

Splits:
  iid            uniform random, equal sizes
  dirichlet      label skew, per-class proportions ~ Dir(alpha)   (Hsu et al. 2019)
  pathological   label skew, each client gets `classes_per_client` label shards (McMahan et al. 2017)
  quantity       IID labels, client sizes ~ Dir(beta)             (for weighted vs unweighted, E2)

A split is a list of index arrays, one per client, plus a manifest whose hash
identifies it. Every run logs that hash, so two runs on "the same split" can be
checked to really be the same.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dfl.common.hashing import sha256_bytes


@dataclass(frozen=True)
class Split:
    kind: str
    params: dict[str, Any]
    indices: list[np.ndarray]

    @property
    def n_clients(self) -> int:
        return len(self.indices)

    def sizes(self) -> list[int]:
        return [len(ix) for ix in self.indices]

    def digest(self) -> str:
        h = bytearray()
        for i, ix in enumerate(self.indices):
            h += f"{i}:{len(ix)}|".encode()
            h += np.sort(ix).astype("<i8").tobytes()
        return sha256_bytes(bytes(h))

    def class_histograms(self, labels: np.ndarray, num_classes: int) -> list[list[int]]:
        return [np.bincount(labels[ix], minlength=num_classes).tolist() for ix in self.indices]

    def manifest(self, labels: np.ndarray, num_classes: int) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "params": self.params,
            "n_clients": self.n_clients,
            "sizes": self.sizes(),
            "class_histograms": self.class_histograms(labels, num_classes),
            "sha256": self.digest(),
        }

    def save(self, path: Path, labels: np.ndarray, num_classes: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), *self.indices)
        path.with_suffix(".json").write_text(json.dumps(self.manifest(labels, num_classes), indent=1))


def iid(labels: np.ndarray, n_clients: int, rng: np.random.Generator) -> Split:
    perm = rng.permutation(len(labels))
    return Split("iid", {}, [np.sort(p) for p in np.array_split(perm, n_clients)])


def dirichlet(
    labels: np.ndarray,
    n_clients: int,
    alpha: float,
    rng: np.random.Generator,
    min_size: int = 10,
    max_tries: int = 1000,
) -> Split:
    num_classes = int(labels.max()) + 1
    by_class = [np.flatnonzero(labels == c) for c in range(num_classes)]
    for _ in range(max_tries):
        buckets: list[list[np.ndarray]] = [[] for _ in range(n_clients)]
        for c in range(num_classes):
            idx = rng.permutation(by_class[c])
            p = rng.dirichlet(np.full(n_clients, alpha))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx, cuts)):
                buckets[k].append(part)
        out = [np.sort(np.concatenate(b)) for b in buckets]
        if min(len(o) for o in out) >= min_size:
            return Split("dirichlet", {"alpha": alpha, "min_size": min_size}, out)
    raise RuntimeError(f"could not draw a Dirichlet({alpha}) split with min size {min_size}")


def pathological(
    labels: np.ndarray, n_clients: int, classes_per_client: int, rng: np.random.Generator
) -> Split:
    """Sort by label, cut into n_clients * classes_per_client shards, deal them out at random."""
    order = np.argsort(labels, kind="stable")
    shards = np.array_split(order, n_clients * classes_per_client)
    deal = rng.permutation(len(shards))
    out = []
    for k in range(n_clients):
        mine = deal[k * classes_per_client : (k + 1) * classes_per_client]
        out.append(np.sort(np.concatenate([shards[s] for s in mine])))
    return Split("pathological", {"classes_per_client": classes_per_client}, out)


def quantity(
    labels: np.ndarray, n_clients: int, beta: float, rng: np.random.Generator, min_size: int = 10
) -> Split:
    n = len(labels)
    p = rng.dirichlet(np.full(n_clients, beta))
    sizes = np.maximum((p * n).astype(int), min_size)
    sizes[-1] = n - sizes[:-1].sum()
    if sizes[-1] < min_size:
        raise RuntimeError("quantity split left the last client too small; lower beta or n_clients")
    perm = rng.permutation(n)
    out = np.split(perm, np.cumsum(sizes)[:-1])
    return Split("quantity", {"beta": beta}, [np.sort(o) for o in out])


def split_for_run(cfg: dict[str, Any], labels: np.ndarray) -> Split:
    """The split a run uses. Emulation and deployment both call this, so they agree."""
    from dfl.common.seeds import rng

    return make_split(cfg["split"], labels, int(cfg["clients"]["n"]), rng(int(cfg["seed"]), "split"))


def client_id(index: int) -> str:
    return f"c{index:03d}"


def make_split(cfg: dict[str, Any], labels: np.ndarray, n_clients: int, rng: np.random.Generator) -> Split:
    kind = cfg["kind"]
    if kind == "iid":
        return iid(labels, n_clients, rng)
    if kind == "dirichlet":
        return dirichlet(labels, n_clients, float(cfg["alpha"]), rng, int(cfg.get("min_size", 10)))
    if kind == "pathological":
        return pathological(labels, n_clients, int(cfg.get("classes_per_client", 2)), rng)
    if kind == "quantity":
        return quantity(labels, n_clients, float(cfg.get("beta", 0.5)), rng)
    raise KeyError(f"unknown split kind {kind!r}")

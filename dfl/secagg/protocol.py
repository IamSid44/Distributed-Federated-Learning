"""Secure aggregation with dropouts (Bonawitz et al., CCS 2017), as pure in-memory logic.

Four rounds per group of clients:

  0 AdvertiseKeys   each client i publishes c_pk_i (share encryption) and s_pk_i (masking).
                    U1 = clients whose keys arrived.
  1 ShareKeys       i draws a fresh self-mask seed b_i, Shamir-shares s_sk_i and b_i
                    t-of-|U1|, and sends share j, encrypted under agree(c_sk_i, c_pk_j), to j
                    via the server. U2 = clients whose shares arrived.
  2 MaskedInput     i uploads y_i = x_i + PRG(b_i) + sum_{j in U2, j != i} sign(i, j) PRG(s_ij)
                    mod 2^32, sign +1 if i < j else -1, s_ij = agree(s_sk_i, s_pk_j). Pairwise
                    masks cancel in a sum over everyone. U3 = survivors whose y_i arrived.
  3 Unmask          the server announces S = U3 and D = U2 \\ U3. Each survivor reveals its share
                    of b_j for every j in S and of s_sk_j for every j in D, never both for one j.
                    With t shares the server rebuilds b_j (to strip self-masks) and s_sk_j (to
                    strip the dropped clients' leftover pairwise masks) and learns sum_{S} x_i.

For any client the server sees shares of b_j or of s_sk_j, never both, so it can
remove exactly one of the two masks on an individual input and learns nothing
beyond the sum. That holds only if S and D are fixed before any share is
revealed and never change; in the deployed system S and D are committed to the
Raft log before the first UnmaskRequest (section 6), and each client persists
which share type it revealed for each peer (RevealStore) and refuses the other
type afterwards, whichever leader asks.

SecAgg+ (Bell et al., CCS 2020; graph.py): pass `neighbours` and every step is restricted to
the client's neighbourhood N(i) in a sparse k-regular graph. i shares s_sk_i and b_i
t-of-|N(i) & U1| + 1 with N(i) & U1 and itself, masks pairwise only with N(i) & U2, and reveals
shares only of itself and its neighbours. The server rebuilds b_i from the shares held in
N(i) + {i} and s_sk_j of a dropout j from those held in N(j), and strips j's leftover masks
only from its surviving neighbours. Per-client cost falls from O(n) to O(k) = O(log n).
neighbours=None is the complete graph (classic Bonawitz).
"""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dfl.crypto import shamir
from dfl.crypto.primitives import agree, new_keypair, open_sealed, prg_uint32, seal
from dfl.secagg.graph import neighbourhoods, plus_degree, plus_threshold, unmask_feasible

MOD_BITS = 32


class SecAggAbort(Exception):
    """Fewer than t participants at some step: the group's sum cannot be computed."""


class RevealRefused(Exception):
    """A client refused an unmask request that would break the one-share-type rule."""


class NeighbourMismatch(SecAggAbort):
    """SecAgg+: the leader named peers outside this client's neighbourhood in the logged graph."""


# ---------------------------------------------------------------- fixed point
def quantize(x: np.ndarray, scale_bits: int, group_size: int,
             rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Stochastic rounding to fixed point, then two's complement mod 2^32.

    Values are saturated so that the sum of `group_size` inputs cannot wrap around:
    |x| * 2^s <= (2^31 - 1) / group_size. Returns (uint32 vector, number saturated).
    Stochastic rounding keeps each coordinate unbiased: E[q] = x * 2^s.
    """
    limit = (2**31 - 1) // group_size
    v = np.asarray(x, dtype=np.float64) * float(2**scale_bits)
    q = np.floor(v + rng.random(v.shape))
    saturated = int(np.count_nonzero(np.abs(q) > limit))
    q = np.clip(q, -limit, limit).astype(np.int64)
    return (q & 0xFFFFFFFF).astype(np.uint32), saturated


def dequantize(total: np.ndarray, scale_bits: int) -> np.ndarray:
    """Map a mod-2^32 sum back to signed integers, then to floats."""
    s = total.astype(np.int64)
    s = np.where(s >= 2**31, s - 2**32, s)
    return s.astype(np.float64) / float(2**scale_bits)


# ---------------------------------------------------------------- reveal store
class RevealStore:
    """Per-client persistent record of which share type was revealed for each (round, peer).

    Written to disk before the shares leave the client, so a crash and restart, or a
    new leader asking again, cannot extract the other share type."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.revealed: dict[str, str] = {}
        if self.path and self.path.exists():
            self.revealed = json.loads(self.path.read_text())

    @staticmethod
    def _key(round_id: int, peer: str) -> str:
        return f"{round_id}:{peer}"

    def check(self, round_id: int, peer: str, kind: str) -> None:
        prev = self.revealed.get(self._key(round_id, peer))
        if prev is not None and prev != kind:
            raise RevealRefused(f"round {round_id}: already revealed {prev!r} share of {peer}, "
                                f"refusing {kind!r}")

    def record(self, round_id: int, items: list[tuple[str, str]]) -> None:
        for peer, kind in items:
            self.revealed[self._key(round_id, peer)] = kind
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("w") as f:
                json.dump(self.revealed, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            _fsync_dir(self.path.parent)


def _fsync_dir(path: Path) -> None:
    """Make a rename durable (POSIX). Windows cannot open a directory for fsync; NTFS journals
    the rename itself."""
    flag = getattr(os, "O_DIRECTORY", None)
    if flag is None:
        return
    fd = os.open(path, os.O_RDONLY | flag)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sign(i: str, j: str) -> int:
    return 1 if i < j else -1


def _info(kind: str, round_id: int, group_id: int) -> bytes:
    return f"dfl-secagg|{kind}|r{round_id}|g{group_id}".encode()


def _apply(acc: np.ndarray, vec: np.ndarray, sign: int) -> None:
    if sign > 0:
        acc += vec
    else:
        acc -= vec  # uint32 arithmetic wraps: exactly mod 2^32


def _combine(shares: list, t: int, what: str) -> bytes:
    try:
        return shamir.combine(shares, t)
    except ValueError as e:
        raise SecAggAbort(f"cannot rebuild {what}: {e}") from e


# ---------------------------------------------------------------- client
@dataclass
class SecAggClient:
    client_id: str
    round_id: int
    group_id: int
    t: int
    store: RevealStore = field(default_factory=RevealStore)
    neighbours: list[str] | None = None  # SecAgg+: N(i), excluding self; None: everyone

    def __post_init__(self) -> None:
        if self.neighbours is not None:
            self.neighbours = sorted(set(self.neighbours) - {self.client_id})
        self.c_sk, self.c_pk = new_keypair()
        self.s_sk, self.s_pk = new_keypair()
        self.b = secrets.token_bytes(32)
        self.roster: dict[str, tuple[bytes, bytes]] = {}
        self.u1: list[str] = []
        self.u2: list[str] = []
        self.held: dict[str, tuple[bytes, bytes]] = {}  # from -> (share of s_sk, share of b)

    def _hood(self) -> set[str] | None:
        """N(i) + {i}, or None for the complete graph."""
        return None if self.neighbours is None else {*self.neighbours, self.client_id}

    def check_graph(self, seed: int, members: list[str], degree: int,
                    t_frac: float | None = None) -> None:
        """SecAgg+: refuse unless our neighbours are exactly those of the graph recomputed from
        (seed, round, group, members, degree) and, given t_frac, t is not below the configured
        threshold (a lower t would let fewer colluders rebuild our secrets)."""
        k = plus_degree(len(members), degree)
        expected = neighbourhoods(seed, self.round_id, self.group_id, members, k).get(self.client_id)
        if expected is None:
            raise NeighbourMismatch(f"{self.client_id} is not a member of group {self.group_id}")
        claimed = self.neighbours if self.neighbours is not None \
            else sorted(set(members) - {self.client_id})
        if claimed != expected:
            raise NeighbourMismatch(f"neighbours {claimed} != {expected} implied by the logged graph")
        if t_frac is not None and self.t < plus_threshold(k, t_frac):
            raise NeighbourMismatch(f"t = {self.t} is below the SecAgg+ threshold "
                                    f"{plus_threshold(k, t_frac)}")

    # round 0
    def advertise(self) -> tuple[bytes, bytes]:
        return self.c_pk, self.s_pk

    # round 1
    def share_keys(self, roster: dict[str, tuple[bytes, bytes]]) -> dict[str, bytes]:
        """`roster`: U1 keys of our neighbourhood (all of U1 if classic)."""
        if self.client_id not in roster:
            raise SecAggAbort("own keys missing from the roster")
        hood = self._hood()
        if hood is not None and not set(roster) <= hood:
            raise NeighbourMismatch(f"roster names non-neighbours {sorted(set(roster) - hood)}")
        if len(roster) < self.t:
            raise SecAggAbort(f"|U1| = {len(roster)} < t = {self.t}")
        self.roster = dict(roster)
        self.u1 = sorted(roster)
        n = len(self.u1)
        s_shares = shamir.split(self.s_sk, n, self.t)
        b_shares = shamir.split(self.b, n, self.t)
        out = {}
        for pos, j in enumerate(self.u1):
            body = (shamir.encode_share(s_shares[pos]) + shamir.encode_share(b_shares[pos]))
            if j == self.client_id:
                self.held[j] = (body[: len(body) // 2], body[len(body) // 2 :])
                continue
            key = agree(self.c_sk, roster[j][0], _info("enc", self.round_id, self.group_id))
            out[j] = seal(key, body, f"{self.round_id}|{self.group_id}|{self.client_id}|{j}".encode())
        return out

    # round 2
    def masked_input(self, incoming: dict[str, bytes], x: np.ndarray) -> np.ndarray:
        """`incoming`: ciphertexts addressed to us, keyed by sender. Senders plus us form U2
        (our part of it, under SecAgg+)."""
        hood = self._hood()
        for frm, ct in incoming.items():
            if hood is not None and frm not in hood:
                raise NeighbourMismatch(f"share from {frm}, who is not a neighbour")
            if frm not in self.roster:
                raise SecAggAbort(f"share from {frm}, who is not in U1")
            key = agree(self.c_sk, self.roster[frm][0], _info("enc", self.round_id, self.group_id))
            body = open_sealed(key, ct, f"{self.round_id}|{self.group_id}|{frm}|{self.client_id}".encode())
            self.held[frm] = (body[: len(body) // 2], body[len(body) // 2 :])
        self.u2 = sorted(set(incoming) | {self.client_id})
        if len(self.u2) < self.t:
            raise SecAggAbort(f"|U2| = {len(self.u2)} < t = {self.t}")
        y = np.asarray(x, dtype=np.uint32).copy()
        y += prg_uint32(self.b, y.size)
        info = _info("mask", self.round_id, self.group_id)
        for j in self.u2:
            if j != self.client_id:
                mask = prg_uint32(agree(self.s_sk, self.roster[j][1], info), y.size)
                _apply(y, mask, _sign(self.client_id, j))
        return y

    # round 3
    def unmask(self, survivors: list[str], dropouts: list[str]) -> tuple[dict[str, bytes], dict[str, bytes]]:
        """Reveal b-shares for survivors and s_sk-shares for dropouts. Refuses anything that
        could expose an individual input. SecAgg+: only for ourselves and our neighbours, and
        only if at least t of our neighbourhood (us included) survived."""
        S, D = set(survivors), set(dropouts)
        if S & D:
            raise RevealRefused("a client cannot be both survivor and dropout")
        if self.client_id not in S:
            raise RevealRefused("we are not in the survivor set")
        hood = self._hood()
        if hood is None:
            if len(S) < self.t:
                raise RevealRefused(f"|S| = {len(S)} < t = {self.t}: the sum would cover too few inputs")
            if not (S | D) <= set(self.u2):
                raise RevealRefused("survivor/dropout sets name clients outside U2")
        else:
            if len(S & hood) < self.t:
                raise RevealRefused(f"|S & (N(i) + i)| = {len(S & hood)} < t = {self.t}")
            if not (S | D) & hood <= set(self.u2):
                raise RevealRefused("survivor/dropout sets name neighbours outside U2")
            S, D = S & hood, D & hood
        plan = [(j, "b") for j in sorted(S)] + [(j, "s") for j in sorted(D)]
        for j, kind in plan:
            self.store.check(self.round_id, j, kind)
        self.store.record(self.round_id, plan)  # durable before anything leaves
        return ({j: self.held[j][1] for j in sorted(S) if j in self.held},
                {j: self.held[j][0] for j in sorted(D) if j in self.held})


# ---------------------------------------------------------------- server
@dataclass
class SecAggServer:
    """Server side for one group. Holds only public keys, ciphertexts it cannot open, masked
    inputs, and the shares survivors reveal."""

    round_id: int
    group_id: int
    t: int
    roster: dict[str, tuple[bytes, bytes]] = field(default_factory=dict)
    mailbox: dict[str, dict[str, bytes]] = field(default_factory=dict)  # to -> from -> ct
    u2: list[str] = field(default_factory=list)
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    neighbours: dict[str, list[str]] | None = None  # SecAgg+ graph; None: complete

    def _nbrs(self, cid: str, among) -> list[str]:
        """cid's neighbours within `among`, sorted."""
        if self.neighbours is None:
            return sorted(set(among) - {cid})
        return sorted(set(self.neighbours.get(cid, ())) & set(among))

    def add_keys(self, cid: str, c_pk: bytes, s_pk: bytes) -> None:
        self.roster[cid] = (c_pk, s_pk)

    def close_keys(self) -> dict[str, tuple[bytes, bytes]]:
        if len(self.roster) < self.t:
            raise SecAggAbort(f"|U1| = {len(self.roster)} < t = {self.t}")
        return dict(sorted(self.roster.items()))

    def roster_for(self, cid: str) -> dict[str, tuple[bytes, bytes]]:
        """The KeyRoster client cid gets: U1 keys of its neighbourhood (all of U1 if classic)."""
        keep = {*self._nbrs(cid, self.roster), cid}
        return {c: k for c, k in sorted(self.roster.items()) if c in keep}

    def add_shares(self, frm: str, cts: dict[str, bytes]) -> None:
        for to, ct in cts.items():
            self.mailbox.setdefault(to, {})[frm] = ct
        self.u2 = sorted(set(self.u2) | {frm})

    def close_shares(self) -> dict[str, dict[str, bytes]]:
        """Per recipient, the ciphertexts from its U2 neighbours only."""
        if len(self.u2) < self.t:
            raise SecAggAbort(f"|U2| = {len(self.u2)} < t = {self.t}")
        u2 = set(self.u2)
        out = {}
        for to, box in self.mailbox.items():
            if to in u2:
                ok = set(self._nbrs(to, u2))
                out[to] = {f: ct for f, ct in box.items() if f in ok}
        return out

    def add_input(self, cid: str, y: np.ndarray) -> None:
        if cid in self.u2:
            self.inputs[cid] = y

    def survivor_sets(self) -> tuple[list[str], list[str]]:
        S = sorted(self.inputs)
        if len(S) < self.t:
            raise SecAggAbort(f"|U3| = {len(S)} < t = {self.t}")
        D = sorted(set(self.u2) - set(S))
        if self.neighbours is not None:
            why = unmask_feasible(self.neighbours, S, D, self.t)
            if why:
                raise SecAggAbort(why)
        return S, D

    def unmask(self, survivors: list[str], dropouts: list[str],
               responses: dict[str, tuple[dict[str, bytes], dict[str, bytes]]],
               total: np.ndarray | None = None) -> np.ndarray:
        """`responses`: survivor -> (b-shares by owner, s_sk-shares by owner). Returns sum mod 2^32.
        `total`: the survivors' masked inputs, already summed (instead of `self.inputs`)."""
        if len(responses) < self.t:
            raise SecAggAbort(f"{len(responses)} unmask responses < t = {self.t}")
        b_sh: dict[str, list] = {}
        s_sh: dict[str, list] = {}
        for _resp, (bs, ss) in sorted(responses.items()):
            for owner, sh in bs.items():
                b_sh.setdefault(owner, []).append(shamir.decode_share(sh))
            for owner, sh in ss.items():
                s_sh.setdefault(owner, []).append(shamir.decode_share(sh))
        if total is None:
            total = np.zeros(next(iter(self.inputs.values())).size, dtype=np.uint32)
            for cid in survivors:
                total += self.inputs[cid]
        else:
            total = np.array(total, dtype=np.uint32, copy=True)
        d = total.size
        for j in survivors:  # strip self-masks
            total -= prg_uint32(_combine(b_sh.get(j, []), self.t, f"b of {j}"), d)
        info = _info("mask", self.round_id, self.group_id)
        for dj in dropouts:  # strip the pairwise masks dj's surviving neighbours still carry
            s_sk = _combine(s_sh.get(dj, []), self.t, f"s_sk of {dj}")
            for k in self._nbrs(dj, survivors):
                mask = prg_uint32(agree(s_sk, self.roster[k][1], info), d)
                _apply(total, mask, -_sign(k, dj))
        return total

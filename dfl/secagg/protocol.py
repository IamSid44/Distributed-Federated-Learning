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

MOD_BITS = 32


class SecAggAbort(Exception):
    """Fewer than t participants at some step: the group's sum cannot be computed."""


class RevealRefused(Exception):
    """A client refused an unmask request that would break the one-share-type rule."""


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


def _sign(i: str, j: str) -> int:
    return 1 if i < j else -1


def _info(kind: str, round_id: int, group_id: int) -> bytes:
    return f"dfl-secagg|{kind}|r{round_id}|g{group_id}".encode()


def _apply(acc: np.ndarray, vec: np.ndarray, sign: int) -> None:
    if sign > 0:
        acc += vec
    else:
        acc -= vec  # uint32 arithmetic wraps: exactly mod 2^32


# ---------------------------------------------------------------- client
@dataclass
class SecAggClient:
    client_id: str
    round_id: int
    group_id: int
    t: int
    store: RevealStore = field(default_factory=RevealStore)

    def __post_init__(self) -> None:
        self.c_sk, self.c_pk = new_keypair()
        self.s_sk, self.s_pk = new_keypair()
        self.b = secrets.token_bytes(32)
        self.roster: dict[str, tuple[bytes, bytes]] = {}
        self.u1: list[str] = []
        self.u2: list[str] = []
        self.held: dict[str, tuple[bytes, bytes]] = {}  # from -> (share of s_sk, share of b)

    # round 0
    def advertise(self) -> tuple[bytes, bytes]:
        return self.c_pk, self.s_pk

    # round 1
    def share_keys(self, roster: dict[str, tuple[bytes, bytes]]) -> dict[str, bytes]:
        if self.client_id not in roster:
            raise SecAggAbort("own keys missing from the roster")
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
        """`incoming`: ciphertexts addressed to us, keyed by sender. Senders plus us form U2."""
        for frm, ct in incoming.items():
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
        could expose an individual input."""
        S, D = set(survivors), set(dropouts)
        if S & D:
            raise RevealRefused("a client cannot be both survivor and dropout")
        if self.client_id not in S:
            raise RevealRefused("we are not in the survivor set")
        if len(S) < self.t:
            raise RevealRefused(f"|S| = {len(S)} < t = {self.t}: the sum would cover too few inputs")
        if not (S | D) <= set(self.u2):
            raise RevealRefused("survivor/dropout sets name clients outside U2")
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

    def add_keys(self, cid: str, c_pk: bytes, s_pk: bytes) -> None:
        self.roster[cid] = (c_pk, s_pk)

    def close_keys(self) -> dict[str, tuple[bytes, bytes]]:
        if len(self.roster) < self.t:
            raise SecAggAbort(f"|U1| = {len(self.roster)} < t = {self.t}")
        return dict(sorted(self.roster.items()))

    def add_shares(self, frm: str, cts: dict[str, bytes]) -> None:
        for to, ct in cts.items():
            self.mailbox.setdefault(to, {})[frm] = ct
        self.u2 = sorted(set(self.u2) | {frm})

    def close_shares(self) -> dict[str, dict[str, bytes]]:
        """Per recipient, the ciphertexts from U2 senders only."""
        if len(self.u2) < self.t:
            raise SecAggAbort(f"|U2| = {len(self.u2)} < t = {self.t}")
        u2 = set(self.u2)
        return {to: {f: ct for f, ct in box.items() if f in u2}
                for to, box in self.mailbox.items() if to in u2}

    def add_input(self, cid: str, y: np.ndarray) -> None:
        if cid in self.u2:
            self.inputs[cid] = y

    def survivor_sets(self) -> tuple[list[str], list[str]]:
        S = sorted(self.inputs)
        if len(S) < self.t:
            raise SecAggAbort(f"|U3| = {len(S)} < t = {self.t}")
        return S, sorted(set(self.u2) - set(S))

    def unmask(self, survivors: list[str], dropouts: list[str],
               responses: dict[str, tuple[dict[str, bytes], dict[str, bytes]]]) -> np.ndarray:
        """`responses`: survivor -> (b-shares by owner, s_sk-shares by owner). Returns sum mod 2^32."""
        if len(responses) < self.t:
            raise SecAggAbort(f"{len(responses)} unmask responses < t = {self.t}")
        b_sh: dict[str, list] = {}
        s_sh: dict[str, list] = {}
        for _resp, (bs, ss) in sorted(responses.items()):
            for owner, sh in bs.items():
                b_sh.setdefault(owner, []).append(shamir.decode_share(sh))
            for owner, sh in ss.items():
                s_sh.setdefault(owner, []).append(shamir.decode_share(sh))
        d = next(iter(self.inputs.values())).size
        total = np.zeros(d, dtype=np.uint32)
        for cid in survivors:
            total += self.inputs[cid]
        for j in survivors:  # strip self-masks
            total -= prg_uint32(shamir.combine(b_sh.get(j, []), self.t), d)
        info = _info("mask", self.round_id, self.group_id)
        for dj in dropouts:  # strip the pairwise masks survivors still carry with each dropout
            s_sk = shamir.combine(s_sh.get(dj, []), self.t)
            for k in survivors:
                mask = prg_uint32(agree(s_sk, self.roster[k][1], info), d)
                _apply(total, mask, -_sign(k, dj))
        return total

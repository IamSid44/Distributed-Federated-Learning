"""Secure aggregation: Shamir, the PRG, and the full four-round protocol under dropouts.
The masked sum must equal the plain sum exactly, in integers (checker C8), and clients
must refuse requests that would reveal both share types for one peer (checker C7)."""

import os
import random

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from dfl.crypto import shamir
from dfl.crypto.primitives import prg_uint32
from dfl.secagg.protocol import (
    RevealRefused,
    RevealStore,
    SecAggAbort,
    SecAggClient,
    SecAggServer,
    dequantize,
    quantize,
)


# ---------------------------------------------------------------- primitives
def test_shamir_threshold():
    secret = os.urandom(32)
    shares = shamir.split(secret, n=7, t=4)
    for subset in (shares[:4], shares[3:], random.Random(0).sample(shares, 5)):
        assert shamir.combine(subset, 4) == secret
    with pytest.raises(ValueError):
        shamir.combine(shares[:3], 4)
    # Interpolating t - 1 shares as if t were smaller gives a field element unrelated to the
    # secret; it falls outside the 256-bit range with probability 1 - 2^-265 and is rejected.
    with pytest.raises(ValueError):
        shamir.combine(shares[:3], 3)
    assert shamir.decode_share(shamir.encode_share(shares[2])) == shares[2]


def test_prg_deterministic_and_seed_sensitive():
    a, b = os.urandom(32), os.urandom(32)
    assert np.array_equal(prg_uint32(a, 1000), prg_uint32(a, 1000))
    assert not np.array_equal(prg_uint32(a, 1000), prg_uint32(b, 1000))
    assert np.array_equal(prg_uint32(a, 10), prg_uint32(a, 1000)[:10])


def test_quantize_roundtrip_unbiased_and_saturating():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, 10_000)
    q, sat = quantize(x, 16, group_size=5, rng=rng)
    assert sat == 0
    assert np.abs(dequantize(q, 16) - x).max() <= 2**-16
    big = np.array([1e9, -1e9])
    q, sat = quantize(big, 16, group_size=5, rng=rng)
    assert sat == 2
    # Saturated values from a full group still cannot wrap the sum.
    total = np.zeros(2, dtype=np.uint32)
    for _ in range(5):
        total += q
    assert np.all(np.sign(dequantize(total, 16)) == np.sign(big))


# ---------------------------------------------------------------- protocol
def run_protocol(n=6, t=4, d=257, drop_keys=(), drop_shares=(), drop_input=(), drop_unmask=(), seed=0):
    """Drive one group through all four rounds; return (secure sum, plain sum of survivors)."""
    rng = np.random.default_rng(seed)
    ids = [f"c{i}" for i in range(n)]
    xs = {c: rng.integers(0, 2**32, d, dtype=np.uint64).astype(np.uint32) for c in ids}
    clients = {c: SecAggClient(c, round_id=3, group_id=0, t=t) for c in ids}
    srv = SecAggServer(round_id=3, group_id=0, t=t)

    for c in ids:
        if c not in drop_keys:
            srv.add_keys(c, *clients[c].advertise())
    roster = srv.close_keys()
    for c in roster:
        if c not in drop_shares:
            srv.add_shares(c, clients[c].share_keys(roster))
    mail = srv.close_shares()
    for c in srv.u2:
        y = clients[c].masked_input(mail.get(c, {}), xs[c])
        if c not in drop_input:
            srv.add_input(c, y)
    S, D = srv.survivor_sets()
    responses = {c: clients[c].unmask(S, D) for c in S if c not in drop_unmask}
    secure = srv.unmask(S, D, responses)
    plain = np.zeros(d, dtype=np.uint32)
    for c in S:
        plain += xs[c]
    return secure, plain, S, D, clients


def test_no_dropouts():
    secure, plain, S, D, _ = run_protocol()
    assert np.array_equal(secure, plain) and len(S) == 6 and D == []


@pytest.mark.parametrize("phase", ["drop_keys", "drop_shares", "drop_input", "drop_unmask"])
def test_dropouts_in_every_phase(phase):
    secure, plain, S, D, _ = run_protocol(n=8, t=5, **{phase: ("c1", "c6")})
    assert np.array_equal(secure, plain)
    if phase == "drop_input":
        assert D == ["c1", "c6"]  # their leftover pairwise masks were stripped via s_sk shares


def test_mixed_dropouts_many_seeds():
    for seed in range(20):
        r = random.Random(seed)
        ids = [f"c{i}" for i in range(9)]
        picks = r.sample(ids, 4)
        secure, plain, *_ = run_protocol(n=9, t=5, seed=seed, drop_keys=picks[:1], drop_shares=picks[1:2],
                                         drop_input=picks[2:3], drop_unmask=picks[3:4])
        assert np.array_equal(secure, plain)


def test_too_many_dropouts_abort():
    with pytest.raises(SecAggAbort):
        run_protocol(n=6, t=4, drop_input=("c0", "c1", "c2"))
    with pytest.raises(SecAggAbort):
        run_protocol(n=6, t=4, drop_unmask=("c0", "c1", "c2"))


def test_client_refuses_to_reveal_both_share_types(tmp_path):
    secure, plain, S, D, clients = run_protocol(n=6, t=4, drop_input=("c5",))
    c0 = clients["c0"]
    # A second leader (or a malicious one) now claims c1 dropped, to get s_sk_c1 and strip both
    # masks from c1's input. c0 already revealed c1's b-share, so it must refuse.
    with pytest.raises(RevealRefused):
        c0.unmask([c for c in S if c != "c1"], [*D, "c1"])
    # Asking again with the same committed sets is fine (idempotent after failover).
    c0.unmask(S, D)


def test_reveal_state_survives_restart(tmp_path):
    path = tmp_path / "reveals.json"
    store = RevealStore(path)
    store.record(7, [("c1", "b")])
    again = RevealStore(path)  # client process restarted
    with pytest.raises(RevealRefused):
        again.check(7, "c1", "s")
    again.check(7, "c1", "b")
    again.check(8, "c1", "s")  # other rounds are independent


def test_unmask_refuses_unsafe_requests():
    *_, S, D, clients = run_protocol(n=6, t=4)
    c = clients[S[0]]
    with pytest.raises(RevealRefused):
        c.unmask(S[:3], [])           # fewer than t survivors: sum of too few inputs
    with pytest.raises(RevealRefused):
        c.unmask(S, [S[1]])           # overlapping sets


def test_tampered_share_rejected():
    ids = ["c0", "c1", "c2"]
    clients = {c: SecAggClient(c, 0, 0, t=2) for c in ids}
    roster = {c: clients[c].advertise() for c in ids}
    out = clients["c0"].share_keys(roster)
    for c in ("c1", "c2"):
        clients[c].share_keys(roster)
    bad = bytearray(out["c1"])
    bad[-1] ^= 1
    with pytest.raises(InvalidTag):
        clients["c1"].masked_input({"c0": bytes(bad)}, np.zeros(4, dtype=np.uint32))

"""Shamir t-of-n secret sharing over a prime field (our own; the protocol is ours, the
primitives below it come from `cryptography`).

Secrets are 32-byte strings (X25519 private keys and self-mask seeds), so the
field is GF(p) with p = 2^521 - 1, a Mersenne prime comfortably larger than
2^256. A share is (x, y) with x in 1..n; any t shares reconstruct the secret by
Lagrange interpolation at 0, and t - 1 shares are uniformly distributed, so they
reveal nothing about it.
"""

from __future__ import annotations

import secrets as _secrets

P = 2**521 - 1
SECRET_BYTES = 32
SHARE_BYTES = 66  # ceil(521 / 8)


def _eval(coeffs: list[int], x: int) -> int:
    acc = 0
    for c in reversed(coeffs):  # Horner
        acc = (acc * x + c) % P
    return acc


def split(secret: bytes, n: int, t: int, rand=None) -> list[tuple[int, int]]:
    """Shares for x = 1..n of a `SECRET_BYTES`-long secret, threshold t."""
    if len(secret) != SECRET_BYTES:
        raise ValueError(f"secret must be {SECRET_BYTES} bytes")
    if not 1 <= t <= n:
        raise ValueError(f"need 1 <= t <= n, got t={t}, n={n}")
    r = rand or _secrets.SystemRandom()
    coeffs = [int.from_bytes(secret, "big")] + [r.randrange(P) for _ in range(t - 1)]
    return [(x, _eval(coeffs, x)) for x in range(1, n + 1)]


def combine(shares: list[tuple[int, int]], t: int) -> bytes:
    """Reconstruct from at least t distinct shares (extra shares are ignored)."""
    pts = {}
    for x, y in shares:
        pts.setdefault(x, y)
    if len(pts) < t:
        raise ValueError(f"need {t} distinct shares, got {len(pts)}")
    xs = sorted(pts)[:t]
    secret = 0
    for i in xs:
        num, den = 1, 1
        for j in xs:
            if j != i:
                num = num * (-j) % P
                den = den * (i - j) % P
        secret = (secret + pts[i] * num * pow(den, -1, P)) % P
    if secret >= 2 ** (8 * SECRET_BYTES):
        raise ValueError("reconstruction is not a valid secret (wrong or corrupted shares)")
    return secret.to_bytes(SECRET_BYTES, "big")


def encode_share(share: tuple[int, int]) -> bytes:
    x, y = share
    return x.to_bytes(2, "big") + y.to_bytes(SHARE_BYTES, "big")


def decode_share(data: bytes) -> tuple[int, int]:
    return int.from_bytes(data[:2], "big"), int.from_bytes(data[2:], "big")

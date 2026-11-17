"""Fixed-point encoding for deterministic aggregation.

Float addition is not associative, so a sum depends on arrival order and two
leaders could disagree bit for bit. Integer addition is associative. We encode
each weighted update as round(x * 2^s) in int64, sum the integers, and decode
once. The result is identical for any order and on any machine.

Encoding goes through float64: multiplying by a power of two is exact, and
round-half-to-even is fully specified by IEEE 754.
"""

from __future__ import annotations

import torch

INT64_SAFE = 2**62


def encode(x: torch.Tensor, scale_bits: int) -> torch.Tensor:
    q = torch.round(x.detach().to("cpu", torch.float64) * float(2**scale_bits))
    if q.numel() and not bool(torch.isfinite(q).all()):
        raise OverflowError("non-finite value (NaN or inf) cannot be encoded in fixed point")
    if q.numel() and float(q.abs().max()) >= INT64_SAFE:
        raise OverflowError(f"value too large for fixed point with {scale_bits} fractional bits")
    return q.to(torch.int64)


def decode(q: torch.Tensor, scale_bits: int) -> torch.Tensor:
    return q.to(torch.float64) / float(2**scale_bits)


def checked_sum(qs: list[torch.Tensor]) -> torch.Tensor:
    """Sum int64 vectors, refusing any input set whose worst case could overflow."""
    if not qs:
        raise ValueError("nothing to sum")
    bound = sum(int(q.abs().max()) for q in qs)
    if bound >= INT64_SAFE:
        raise OverflowError("fixed-point sum could overflow int64; lower scale_bits")
    total = torch.zeros_like(qs[0])
    for q in qs:
        total += q
    return total

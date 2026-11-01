"""Uplink compression (WS7), plain mode only: what a client sends instead of its float32 delta.

  none   32 bits per coordinate
  q8     stochastic rounding to 8 bits with one float32 scale per vector (max |x|): 8 bits/coord
  qsgd   QSGD (Alistarh et al. 2017): the norm plus, per coordinate, a sign and one of `levels`
         stochastic levels of |x| / norm; unbiased. ceil(log2(levels + 1)) + 1 bits/coord
  topk   the k = frac * n largest-magnitude coordinates as (int32 index, float32 value) pairs. With
         error feedback (Seide et al. 2014; Stich et al. 2018) the client adds what it left out
         last time before choosing, so nothing is lost for good, only delayed

compress() returns the vector the server reconstructs and the bytes on the wire. Randomness
comes from the root seed per (client, round).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from dfl.common.seeds import torch_gen

KINDS = ("none", "q8", "qsgd", "topk")


class Compressor:
    def __init__(self, cfg: dict[str, Any]):
        self.kind = cfg.get("kind", "none")
        if self.kind not in KINDS:
            raise ValueError(f"comm.compression.kind must be one of {KINDS}")
        self.frac = float(cfg.get("frac", 0.01))
        self.levels = int(cfg.get("levels", 16))
        self.error_feedback = bool(cfg.get("error_feedback", True))
        self.residual: dict[str, torch.Tensor] = {}  # top-k error memory, per client

    def compress(self, delta: torch.Tensor, client: str, seed: int, round_id: int) -> tuple[torch.Tensor, int]:
        n = delta.numel()
        if self.kind == "none":
            return delta, 4 * n
        g = torch_gen(seed, "compress", client, round_id, device=delta.device)
        if self.kind == "q8":
            scale = float(delta.abs().max()) or 1.0
            v = delta / scale * 127.0
            q = torch.floor(v + torch.rand(v.shape, generator=g, device=v.device, dtype=v.dtype)).clamp(-127, 127)
            return q * (scale / 127.0), n + 4
        if self.kind == "qsgd":
            norm = float(delta.norm()) or 1.0
            s = self.levels
            v = delta.abs() / norm * s
            lvl = torch.floor(v + torch.rand(v.shape, generator=g, device=v.device, dtype=v.dtype))
            out = torch.sign(delta) * lvl * (norm / s)
            bits = math.ceil(math.log2(s + 1)) + 1
            return out, math.ceil(n * bits / 8) + 4
        # top-k
        x = delta + self.residual[client] if self.error_feedback and client in self.residual else delta
        k = max(1, int(round(self.frac * n)))
        idx = torch.topk(x.abs(), k, sorted=False).indices
        out = torch.zeros_like(x)
        out[idx] = x[idx]
        if self.error_feedback:
            self.residual[client] = x - out
        return out, 8 * k

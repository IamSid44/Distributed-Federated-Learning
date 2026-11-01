"""Client pipeline transforms for differential privacy (WS4).

Order is fixed by Stage: clip -> (weight) -> noise -> quantize -> (mask). The pipeline runner
applies the aggregation weight between CLIP and NOISE, so clipping bounds the raw delta and a
weight <= 1 can only shrink a client's contribution.

dp.mode (config):
  off          no transforms
  clip         clipping only (the accuracy cost of clipping alone)
  central      clip on the client; the server adds N(0, sigma^2 C^2) to the sum
  distributed  clip, then each client adds N(0, sigma^2 C^2 / K) and quantizes, so any K
               survivors together contribute variance sigma^2 C^2 and the server never adds noise
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from dfl.common.seeds import rng, torch_gen
from dfl.interfaces import Delta, RoundContext, Stage, Transform
from dfl.secagg.protocol import dequantize, quantize

DP_MODES = ("off", "clip", "central", "distributed")


class Clip(Transform):
    stage: ClassVar[Stage] = Stage.CLIP
    name: ClassVar[str] = "clip"

    def __init__(self, bound: float):
        self.bound = float(bound)
        self.clipped = 0  # how many updates were scaled down, for the run log
        self.seen = 0

    def apply(self, delta: Delta, ctx: RoundContext) -> Delta:
        norm = float(delta.norm())
        self.seen += 1
        if norm <= self.bound:
            return delta
        self.clipped += 1
        return delta * (self.bound / norm)


class GaussianNoise(Transform):
    """Distributed DP: this client's share of the noise, sized for K survivors, not the cohort,
    so dropouts down to K never reduce the total below sigma^2 C^2."""

    stage: ClassVar[Stage] = Stage.NOISE
    name: ClassVar[str] = "dp_noise"

    def __init__(self, sigma: float, bound: float):
        self.sigma = float(sigma)
        self.bound = float(bound)

    def apply(self, delta: Delta, ctx: RoundContext) -> Delta:
        std = self.sigma * self.bound / math.sqrt(max(int(ctx.min_participants), 1))
        g = torch_gen(ctx.root_seed, "dp_noise", ctx.client_id, ctx.round_id, device=delta.device)
        return delta + std * torch.randn(delta.shape, generator=g, device=delta.device, dtype=delta.dtype)


def scale_bits_for(bound: float, sigma: float, k: int, group_size: int) -> int:
    """Largest s with  group_size * (C + 6 sigma C / sqrt(K)) * 2^s < 2^31  (section 7, step 6)."""
    worst = float(bound) + 6.0 * float(sigma) * float(bound) / math.sqrt(max(k, 1))
    return int(math.floor(math.log2((2**31 - 1) / (group_size * worst))))


class StochasticQuantize(Transform):
    """Stochastic rounding to fixed point mod 2^32, exactly as the SecAgg client does.

    Emulation dequantizes right away: SecAgg's masks cancel and a group sum of these values
    cannot wrap at this scale, so the server would recover the same sum."""

    stage: ClassVar[Stage] = Stage.QUANTIZE
    name: ClassVar[str] = "quantize"

    def __init__(self, scale_bits: int, group_size: int):
        self.scale_bits = int(scale_bits)
        self.group_size = int(group_size)
        self.saturated = 0

    def apply(self, delta: Delta, ctx: RoundContext) -> Delta:
        r = rng(ctx.root_seed, "quant", ctx.client_id, ctx.round_id)
        q, sat = quantize(delta.detach().cpu().numpy(), self.scale_bits, self.group_size, r)
        self.saturated += sat
        out = dequantize(q, self.scale_bits)
        return torch.from_numpy(out).to(device=delta.device, dtype=delta.dtype)


@dataclass
class ClientPipeline:
    transforms: list[Transform]

    def run(self, delta: Delta, weight: float, ctx: RoundContext) -> Delta:
        """Returns the weighted, transformed update  T(w * clip(delta))."""
        out, weighted = delta, False
        for t in sorted(self.transforms, key=lambda t: t.stage):
            if not weighted and t.stage > Stage.CLIP:
                out, weighted = out * weight, True
            out = t.apply(out, ctx)
        return out if weighted else out * weight

    def get(self, cls: type[Transform]) -> Any:
        return next((t for t in self.transforms if isinstance(t, cls)), None)


def dp_weight(n_k: int, dp: dict[str, Any], weighting: str) -> float:
    """Aggregation weight in DP mode: min(n_k / n_cap, 1), so one client's influence stays bounded."""
    if weighting != "samples" or not dp.get("weight_cap"):
        return 1.0
    return min(float(n_k) / float(dp["weight_cap"]), 1.0)


def build_pipeline(dp: dict[str, Any], k: int, cohort: int) -> ClientPipeline | None:
    mode = dp["mode"]
    if mode not in DP_MODES:
        raise ValueError(f"dp.mode must be one of {DP_MODES}, got {mode!r}")
    if mode == "off":
        return None
    c, sigma = float(dp["clip"]), float(dp["sigma"])
    ts: list[Transform] = [Clip(c)]
    if mode == "distributed":
        s = dp.get("scale_bits") or scale_bits_for(c, sigma, k, cohort)
        ts += [GaussianNoise(sigma, c), StochasticQuantize(int(s), cohort)]
    return ClientPipeline(ts)

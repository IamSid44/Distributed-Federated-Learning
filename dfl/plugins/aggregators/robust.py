"""Byzantine-robust aggregators (WS3).

All of them compare per-input means (WeightedInput.mean()): a single client's delta in
plain mode, a group's average delta under grouped SecAgg. Comparing raw group sums
would make groups holding more data look like outliers.

  median        coordinate-wise median                       (Yin et al. 2018)
  trimmed_mean  coordinate-wise mean after dropping beta*m from each end   (Yin et al. 2018)
  krum          the input closest to its m - f - 2 nearest neighbours      (Blanchard et al. 2017)
  multikrum     average of the k best Krum scores                          (Blanchard et al. 2017)
  normclip      clip every input to a norm bound, then weighted FedAvg
  fltrust       weight inputs by ReLU(cosine) with a server update on a small root set,
                rescaled to the server update's norm             (Cao et al. 2021)

All run in float64 on CPU over inputs sorted by source id with deterministic algorithms,
so a new leader recomputes the same bytes.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch

from dfl.interfaces import Aggregator, Delta, RoundContext, WeightedInput


def _stack(inputs: list[WeightedInput]) -> torch.Tensor:
    inputs = sorted(inputs, key=lambda i: i.source_id)
    return torch.stack([i.mean().detach().to("cpu", torch.float64) for i in inputs])


def _out(x: torch.Tensor, like: WeightedInput) -> Delta:
    return x.to(torch.float32).to(like.vector.device)


class CoordinateMedian(Aggregator):
    name: ClassVar[str] = "median"

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        X = _stack(inputs)
        m = X.shape[0]
        s, _ = torch.sort(X, dim=0)
        # even count: mean of the middle two, which is exact and deterministic
        med = s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])
        return _out(med, inputs[0])


class TrimmedMean(Aggregator):
    name: ClassVar[str] = "trimmed_mean"

    def __init__(self, beta: float = 0.1):
        if not 0 <= beta < 0.5:
            raise ValueError("beta must be in [0, 0.5)")
        self.beta = beta

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        X = _stack(inputs)
        m = X.shape[0]
        k = int(math.floor(self.beta * m))
        if m - 2 * k <= 0:
            raise ValueError(f"trimming {k} from each end leaves nothing of {m} inputs")
        s, _ = torch.sort(X, dim=0)
        return _out(s[k : m - k].mean(dim=0), inputs[0])


def _krum_scores(X: torch.Tensor, f: int) -> torch.Tensor:
    m = X.shape[0]
    nb = m - f - 2
    if nb < 1:
        raise ValueError(f"Krum needs m > f + 2 (m={m}, f={f})")
    d2 = torch.cdist(X, X).pow(2)
    s, _ = torch.sort(d2, dim=1)
    return s[:, 1 : nb + 1].sum(dim=1)  # skip the zero distance to itself


class Krum(Aggregator):
    name: ClassVar[str] = "krum"

    def __init__(self, f: int | None = None, multi: int = 1, f_frac: float = 0.3):
        self.f, self.multi, self.f_frac = f, multi, f_frac

    def _f(self, m: int) -> int:
        f = self.f if self.f is not None else int(math.floor(self.f_frac * m))
        return max(0, min(f, m - 3))

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        X = _stack(inputs)
        m = X.shape[0]
        if m < 3:
            return _out(X.mean(dim=0), inputs[0])
        scores = _krum_scores(X, self._f(m))
        k = max(1, min(self.multi, m))
        # stable sort: ties go to the lower source id, so the choice is deterministic
        idx = torch.sort(scores, stable=True).indices[:k]
        ctx.extra["krum_selected"] = sorted(sorted(inputs, key=lambda i: i.source_id)[j].source_id
                                            for j in idx.tolist())
        return _out(X[idx].mean(dim=0), inputs[0])


class NormClip(Aggregator):
    """Clip each input to `bound` (or to the median input norm when bound is None), then
    sample-weighted FedAvg. Limits model-replacement scaling; does not stop an attacker
    whose update already fits under the bound."""

    name: ClassVar[str] = "normclip"

    def __init__(self, bound: float | None = None):
        self.bound = bound

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        inputs = sorted(inputs, key=lambda i: i.source_id)
        X = _stack(inputs)
        norms = X.norm(dim=1)
        bound = self.bound if self.bound is not None else float(norms.median())
        scale = torch.clamp(bound / (norms + 1e-12), max=1.0)
        w = torch.tensor([float(i.weight) for i in inputs], dtype=torch.float64)
        ctx.extra["normclip_bound"] = bound
        return _out((X * scale[:, None] * w[:, None]).sum(dim=0) / w.sum(), inputs[0])


class FLTrust(Aggregator):
    """Needs the server's own update on a small clean root dataset in ctx.extra['server_update']."""

    name: ClassVar[str] = "fltrust"

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        g0 = ctx.extra.get("server_update")
        if g0 is None:
            raise ValueError("FLTrust needs ctx.extra['server_update'] (a root-dataset update)")
        g0 = g0.detach().to("cpu", torch.float64)
        X = _stack(inputs)
        g0n = g0.norm()
        cos = (X @ g0) / (X.norm(dim=1) * g0n + 1e-12)
        trust = torch.relu(cos)
        if float(trust.sum()) == 0.0:
            return _out(torch.zeros_like(g0), inputs[0])
        rescaled = X * (g0n / (X.norm(dim=1) + 1e-12))[:, None]
        ctx.extra["fltrust_trust"] = trust.tolist()
        return _out((trust[:, None] * rescaled).sum(dim=0) / trust.sum(), inputs[0])

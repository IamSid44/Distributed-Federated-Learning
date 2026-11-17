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

import logging
import math
from typing import ClassVar

import torch

from dfl.interfaces import Aggregator, Delta, RoundContext, WeightedInput

log = logging.getLogger(__name__)
_warned: set[tuple[int, int]] = set()  # (m, f) pairs already reported, so a long run warns once


def _stack(inputs: list[WeightedInput]) -> torch.Tensor:
    inputs = sorted(inputs, key=lambda i: i.source_id)
    return torch.stack([i.mean().detach().to("cpu", torch.float64) for i in inputs])


def _out(x: torch.Tensor, like: WeightedInput) -> Delta:
    return x.to(torch.float32).to(like.vector.device)


class CoordinateMedian(Aggregator):
    name: ClassVar[str] = "median"
    needs_individual_updates: ClassVar[bool] = True

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        X = _stack(inputs)
        m = X.shape[0]
        s, _ = torch.sort(X, dim=0)
        # even count: mean of the middle two, which is exact and deterministic
        med = s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])
        return _out(med, inputs[0])


class TrimmedMean(Aggregator):
    name: ClassVar[str] = "trimmed_mean"
    needs_individual_updates: ClassVar[bool] = True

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
    """Krum / Multi-Krum. The guarantee of Blanchard et al. needs m >= 2f + 3 inputs (m > 2f + 2).
    When fewer inputs arrive the rule still runs (f is clamped to m - 3 so the score is defined), but
    the Byzantine bound no longer holds: that is logged as a warning and recorded in ctx.extra as
    krum_guarantee=False (with krum_m, krum_f, krum_f_requested) instead of failing silently."""

    name: ClassVar[str] = "krum"
    needs_individual_updates: ClassVar[bool] = True

    def __init__(self, f: int | None = None, multi: int = 1, f_frac: float = 0.3):
        self.f, self.multi, self.f_frac = f, multi, f_frac

    def _requested_f(self, m: int) -> int:
        return self.f if self.f is not None else int(math.floor(self.f_frac * m))

    def _f(self, m: int) -> int:
        return max(0, min(self._requested_f(m), m - 3))

    def _note_guarantee(self, m: int, ctx: RoundContext) -> None:
        f_req = self._requested_f(m)
        ok = m > 2 * f_req + 2
        ctx.extra.update(krum_guarantee=ok, krum_m=m, krum_f=self._f(m) if m >= 3 else 0, krum_f_requested=f_req)
        if not ok and (m, f_req) not in _warned:
            _warned.add((m, f_req))
            log.warning("Krum: %d inputs with f=%d does not satisfy m > 2f+2; the Byzantine guarantee does not "
                        "hold (f clamped to %d)", m, f_req, self._f(m) if m >= 3 else 0)

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        X = _stack(inputs)
        m = X.shape[0]
        self._note_guarantee(m, ctx)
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
    needs_individual_updates: ClassVar[bool] = True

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
    needs_individual_updates: ClassVar[bool] = True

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

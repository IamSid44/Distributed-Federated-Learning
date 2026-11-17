"""Attacks run inside a malicious client's pipeline (WS3). Data poisoning happens in
poison_shard (before training), model poisoning in corrupt (after training).

  label_flip   train on y -> C - 1 - y
  sign_flip    send -scale * delta
  backdoor     stamp a pixel-pattern trigger on part of the shard, relabel it as the target,
               then boost the update (model replacement, Bagdasaryan et al. 2020)
  alie         "A little is enough" (Baruch et al. 2019): every attacker sends
               mean - z * std of the benign updates, staying inside the spread robust
               aggregators tolerate. Needs the benign statistics (colluding, omniscient attacker)
  adaptive     the backdoor update rescaled to the benign median norm, so norm clipping and
               distance-based screens see nothing unusual (the attacker knows the defense)

Attackers that need benign statistics read them from ctx.extra (benign_mean, benign_std,
benign_norm_median), which the emulator fills in after the honest clients have trained.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import ClassVar

import torch

from dfl.common.seeds import torch_gen
from dfl.interfaces import Attack, Delta, RoundContext, Shard


def stamp_trigger(x: torch.Tensor, size: int = 4, value: float | None = None) -> torch.Tensor:
    """A bright square in the bottom-right corner of every image in x (N, C, H, W)."""
    x = x.clone()
    v = float(x.max()) if value is None else value
    x[..., -size - 1 : -1, -size - 1 : -1] = v
    return x


class LabelFlip(Attack):
    name: ClassVar[str] = "label_flip"

    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes

    def poison_shard(self, shard: Shard, ctx: RoundContext) -> Shard:
        return Shard(shard.client_id, shard.x, self.num_classes - 1 - shard.y)


class SignFlip(Attack):
    name: ClassVar[str] = "sign_flip"

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def corrupt(self, delta: Delta, shard: Shard, ctx: RoundContext) -> Delta:
        return -self.scale * delta


class Backdoor(Attack):
    name: ClassVar[str] = "backdoor"

    def __init__(self, target: int = 0, poison_frac: float = 0.5, boost: float = 1.0, trigger_size: int = 4):
        self.target, self.poison_frac, self.boost, self.size = target, poison_frac, boost, trigger_size
        self.trigger_value: float | None = None

    def poison_shard(self, shard: Shard, ctx: RoundContext) -> Shard:
        n = len(shard)
        k = int(round(self.poison_frac * n))
        g = torch_gen(ctx.root_seed, "backdoor", shard.client_id, ctx.round_id)
        idx = torch.randperm(n, generator=g)[:k].to(shard.x.device)
        if self.trigger_value is None:
            self.trigger_value = float(shard.x.max())
        x, y = shard.x.clone(), shard.y.clone()
        x[idx] = stamp_trigger(x[idx], self.size, self.trigger_value)
        y[idx] = self.target
        return Shard(shard.client_id, x, y)

    def corrupt(self, delta: Delta, shard: Shard, ctx: RoundContext) -> Delta:
        return self.boost * delta


class ALIE(Attack):
    name: ClassVar[str] = "alie"

    def __init__(self, n_clients: int, n_malicious: int, z: float | None = None):
        if z is None:  # Baruch et al.: the largest z that still lands inside the majority
            s = math.floor(n_clients / 2 + 1) - n_malicious
            p = (n_clients - s) / n_clients
            z = NormalDist().inv_cdf(min(max(p, 1e-6), 1 - 1e-6))
        self.z = z

    def corrupt(self, delta: Delta, shard: Shard, ctx: RoundContext) -> Delta:
        mu, sd = ctx.extra.get("benign_mean"), ctx.extra.get("benign_std")
        if mu is None or sd is None:
            raise ValueError("ALIE needs benign_mean and benign_std in ctx.extra")
        return mu - self.z * sd


class AdaptiveBackdoor(Backdoor):
    name: ClassVar[str] = "adaptive"

    def __init__(self, target: int = 0, poison_frac: float = 0.5, norm_factor: float = 1.0,
                 trigger_size: int = 4):
        super().__init__(target, poison_frac, 1.0, trigger_size)
        self.norm_factor = norm_factor

    def corrupt(self, delta: Delta, shard: Shard, ctx: RoundContext) -> Delta:
        ref = ctx.extra.get("benign_norm_median")
        if ref is None:
            raise ValueError("adaptive attack needs benign_norm_median in ctx.extra")
        return delta * (self.norm_factor * float(ref) / (float(delta.norm()) + 1e-12))


NEEDS_BENIGN_STATS = {"alie", "adaptive"}


def malicious_indices(cfg: dict, n_clients: int, seed: int) -> set[int]:
    """Which clients attack: the explicit `clients` list, else round(fraction * N) picked from the
    root seed exactly as the emulator picks them."""
    if cfg.get("name", "none") in (None, "none"):
        return set()
    if cfg.get("clients") is not None:
        return {int(i) for i in cfg["clients"]}
    from dfl.common.seeds import rng

    n_mal = int(round(float(cfg.get("fraction", 0.0)) * n_clients))
    return {int(i) for i in rng(seed, "malicious").choice(n_clients, size=n_mal, replace=False)} if n_mal else set()


def triggered_test_set(x_test: torch.Tensor, y_test: torch.Tensor, attack: Attack, trigger_value: float):
    """Test images not already of the target class, with the trigger stamped on: the backdoor's
    success rate is the fraction classified as the target."""
    keep = y_test != attack.target
    x = stamp_trigger(x_test[keep], attack.size, trigger_value)
    return x, torch.full((len(x),), attack.target, dtype=y_test.dtype, device=y_test.device)


def build_attack(cfg: dict, n_clients: int, n_malicious: int, num_classes: int) -> Attack | None:
    name = cfg.get("name", "none")
    p = dict(cfg.get("params") or {})
    if name in (None, "none"):
        return None
    if name == "label_flip":
        return LabelFlip(num_classes)
    if name == "sign_flip":
        return SignFlip(float(p.get("scale", 1.0)))
    if name == "backdoor":
        return Backdoor(int(p.get("target", 0)), float(p.get("poison_frac", 0.5)), float(p.get("boost", 1.0)),
                        int(p.get("trigger_size", 4)))
    if name == "alie":
        return ALIE(n_clients, n_malicious, p.get("z"))
    if name == "adaptive":
        return AdaptiveBackdoor(int(p.get("target", 0)), float(p.get("poison_frac", 0.5)),
                                float(p.get("norm_factor", 1.0)), int(p.get("trigger_size", 4)))
    raise KeyError(f"unknown attack {name!r}")

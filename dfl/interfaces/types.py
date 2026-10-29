"""Value types shared by every plugin and by both execution modes.

A model, an update and an aggregate are all flat 1-D float32 tensors over the
model's state dict in a fixed key order (see dfl.models.flat). Flat vectors are
what clipping, quantization, masking and robust aggregation operate on, so we
never pass state dicts across plugin boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

# A flat float32 vector: a model, a delta or an aggregate.
Vector = torch.Tensor
Delta = torch.Tensor


@dataclass(frozen=True)
class Shard:
    """One client's private data. In deployment mode it is loaded from the client's own file."""

    client_id: str
    x: torch.Tensor
    y: torch.Tensor

    def __len__(self) -> int:
        return int(self.y.shape[0])


@dataclass(frozen=True)
class WeightedInput:
    """One input to an Aggregator.

    Plain mode: `vector` is a single client's delta and `weight` its aggregation
    weight (n_k, or the capped weight in DP mode); `is_sum` is False.

    Grouped SecAgg mode: `vector` is the unmasked group sum  Σ w_k Δ_k  and
    `weight` is  Σ w_k  for that group; `is_sum` is True. Robust aggregators must
    compare per-input means (vector / weight), never raw group sums, otherwise
    groups holding more data look like outliers.
    """

    source_id: str
    vector: Vector
    weight: float
    is_sum: bool = False

    def mean(self) -> Vector:
        return self.vector / self.weight if self.is_sum else self.vector

    def weighted(self) -> Vector:
        return self.vector if self.is_sum else self.vector * self.weight


@dataclass(frozen=True)
class ClientInfo:
    client_id: str
    n_samples: int
    last_seen: float = 0.0
    alive: bool = True
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoundContext:
    """Everything a plugin may read during one round. Plugins must not mutate it."""

    round_id: int
    root_seed: int
    global_model: Vector
    cfg: dict[str, Any]
    client_id: str | None = None
    n_samples: int = 0
    # Aggregation weight after capping (DP) or normalisation; set by the pipeline runner.
    weight: float = 1.0
    # Minimum participation K; distributed DP noise is sized for it.
    min_participants: int = 1
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClientResult:
    client_id: str
    delta: Delta
    n_samples: int
    weight: float
    train_loss: float
    bytes_up: int = 0
    bytes_down: int = 0
    malicious: bool = False


@dataclass
class RoundResult:
    round_id: int
    new_model: Vector
    accepted: list[str]
    rejected: dict[str, str]
    metrics: dict[str, float] = field(default_factory=dict)
    committed: bool = True

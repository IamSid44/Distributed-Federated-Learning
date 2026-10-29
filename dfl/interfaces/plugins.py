"""The six plugin interfaces. Frozen at tag v0.1-interfaces.

Both execution modes (in-process emulation and gRPC deployment) drive the same
plugin objects, which is what lets experiment E0 compare them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import ClassVar

import numpy as np

from dfl.interfaces.types import ClientInfo, Delta, RoundContext, RoundResult, Shard, Vector, WeightedInput


class Trainer(ABC):
    """Owns the model architecture and local optimisation."""

    @abstractmethod
    def init_model(self, seed: int) -> Vector:
        """Initial global model as a flat vector, deterministic in `seed`."""

    @abstractmethod
    def train(self, model_state: Vector, shard: Shard, ctx: RoundContext) -> tuple[Delta, int, float]:
        """Run local training from `model_state`. Returns (delta, n_k, mean train loss).

        delta = w_local - w_global, never the weights themselves.
        """

    @abstractmethod
    def evaluate(self, model_state: Vector, x, y) -> dict[str, float]:
        """Returns at least {'loss', 'accuracy'}."""


class Stage(IntEnum):
    """Fixed client pipeline order. Stages may be switched off but never reordered.

    The aggregation weight is applied by the pipeline runner between CLIP and
    NOISE, so clipping bounds the raw delta and the weight (≤ 1 in DP mode)
    cannot push a client's contribution past C.
    """

    CLIP = 10
    NOISE = 20
    QUANTIZE = 30
    MASK = 40


class Transform(ABC):
    stage: ClassVar[Stage]
    name: ClassVar[str]

    @abstractmethod
    def apply(self, delta: Delta, ctx: RoundContext) -> Delta: ...


class Aggregator(ABC):
    name: ClassVar[str]
    # True means it must see individual client updates, so it cannot run on
    # SecAgg group sums with group size > 1.
    needs_individual_updates: ClassVar[bool] = False

    @abstractmethod
    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        """Combine inputs into one delta. Inputs arrive sorted by source_id."""


class Attack(ABC):
    """Runs inside a malicious client's pipeline. Both hooks default to no-ops."""

    name: ClassVar[str]

    def poison_shard(self, shard: Shard, ctx: RoundContext) -> Shard:
        """Data poisoning before training (label flip, backdoor trigger)."""
        return shard

    def corrupt(self, delta: Delta, shard: Shard, ctx: RoundContext) -> Delta:
        """Model poisoning after training (sign flip, scaling, ALIE)."""
        return delta


class Selector(ABC):
    name: ClassVar[str]

    @abstractmethod
    def select(self, available: list[ClientInfo], k: int, rng: np.random.Generator) -> list[str]:
        """Choose a cohort of `k` client ids from `available`. Must be deterministic in rng."""


class Mode(ABC):
    name: ClassVar[str]
    # Transform names this mode composes with; enforced when the config is loaded.
    compatible_transforms: ClassVar[frozenset[str]]

    @abstractmethod
    def run_round(self, ctx: RoundContext) -> RoundResult: ...

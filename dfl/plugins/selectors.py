"""Cohort selection."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from dfl.interfaces import ClientInfo, Selector


class RandomSelector(Selector):
    """Uniform sample of alive clients, sorted by id so the cohort is order-independent."""

    name: ClassVar[str] = "random"

    def select(self, available: list[ClientInfo], k: int, rng: np.random.Generator) -> list[str]:
        alive = sorted(c.client_id for c in available if c.alive)
        if k >= len(alive):
            return alive
        pick = rng.choice(len(alive), size=k, replace=False)
        return sorted(alive[i] for i in pick)


SELECTORS: dict[str, type[Selector]] = {"random": RandomSelector}

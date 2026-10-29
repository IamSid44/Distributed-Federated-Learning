"""Sample-weighted Federated Averaging (McMahan et al. 2017).

    Δ = Σ_{k∈A} w_k Δ_k / Σ_{k∈A} w_k

over the accepted set A, where w_k = n_k for spec runs. FedProx uses this same
aggregator; its proximal term lives in the client trainer.
"""

from __future__ import annotations

from typing import ClassVar

import torch

from dfl.common import fixedpoint
from dfl.interfaces import Aggregator, Delta, RoundContext, WeightedInput


class FedAvg(Aggregator):
    name: ClassVar[str] = "fedavg"
    needs_individual_updates: ClassVar[bool] = False

    def __init__(self, fixed_point_bits: int | None = 24):
        # None aggregates in float64 instead; used only to cross-check the integer path.
        self.bits = fixed_point_bits

    def aggregate(self, inputs: list[WeightedInput], ctx: RoundContext) -> Delta:
        if not inputs:
            raise ValueError("FedAvg over an empty accepted set")
        inputs = sorted(inputs, key=lambda i: i.source_id)
        device = inputs[0].vector.device
        total_w = 0.0
        for i in inputs:  # sorted order makes the float64 weight sum deterministic too
            if i.weight <= 0:
                raise ValueError(f"non-positive weight from {i.source_id}")
            total_w += float(i.weight)

        if self.bits is None:
            acc = torch.zeros(inputs[0].vector.numel(), dtype=torch.float64, device=device)
            for i in inputs:
                acc += i.weighted().to(torch.float64)
            return (acc / total_w).to(torch.float32)

        qs = [fixedpoint.encode(i.weighted(), self.bits) for i in inputs]
        summed = fixedpoint.decode(fixedpoint.checked_sum(qs), self.bits)
        return (summed / total_w).to(torch.float32).to(device)

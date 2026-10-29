"""Flatten a module's state dict into one float32 vector and back, in a fixed key order."""

from __future__ import annotations

import torch
from torch import nn


def flatten_state(module: nn.Module) -> torch.Tensor:
    parts = [v.detach().reshape(-1).to(torch.float32) for v in module.state_dict().values()]
    return torch.cat(parts) if parts else torch.empty(0)


def load_flat_(module: nn.Module, flat: torch.Tensor) -> None:
    """Copy `flat` into the module's state in place."""
    offset = 0
    with torch.no_grad():
        for v in module.state_dict().values():
            n = v.numel()
            v.copy_(flat[offset : offset + n].view_as(v).to(v.dtype))
            offset += n
    if offset != flat.numel():
        raise ValueError(f"flat vector has {flat.numel()} values, model needs {offset}")


def num_params(module: nn.Module) -> int:
    return sum(v.numel() for v in module.state_dict().values())

"""Tensor <-> bytes for the blob store. safetensors output is deterministic for a given
tensor, so equal tensors always produce equal blob keys."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save


def vector_to_bytes(v: torch.Tensor, **meta: str) -> bytes:
    return st_save({"v": v.detach().to("cpu").contiguous()}, metadata=meta or None)


def bytes_to_vector(data: bytes, device: str | torch.device = "cpu") -> torch.Tensor:
    return st_load(data)["v"].to(device)


def load_vector(path: str | Path, device: str | torch.device = "cpu") -> torch.Tensor:
    """A flat model or adapter from disk: a .safetensors written by vector_to_bytes, or a .pt tensor."""
    path = Path(path)
    if path.suffix == ".pt":
        return torch.load(path, map_location=device).float()
    return bytes_to_vector(path.read_bytes(), device)

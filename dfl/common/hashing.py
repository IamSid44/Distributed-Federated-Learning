"""SHA-256 everywhere: tensors, configs, split manifests."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import torch


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_bytes(t: torch.Tensor) -> bytes:
    """Canonical bytes of a tensor: dtype tag, shape, then little-endian contiguous CPU data."""
    t = t.detach().to("cpu").contiguous()
    header = f"{t.dtype}|{tuple(t.shape)}|".encode()
    return header + t.numpy().tobytes()


def tensor_hash(t: torch.Tensor) -> str:
    return sha256_bytes(tensor_bytes(t))


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default).encode()


def json_hash(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")

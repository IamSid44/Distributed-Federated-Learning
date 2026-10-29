"""Seed derivation. One root seed per run; everything else is derived from it.

derive_seed(root, "train", client_idx, round_id) always gives the same value,
regardless of which process or execution mode asks, so emulation and deployment
draw identical randomness for the same (client, round).
"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch


def _key_to_int(key: object) -> int:
    if isinstance(key, int) and key >= 0:
        return key
    digest = hashlib.sha256(str(key).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def derive_seed(root: int, *keys: object) -> int:
    ss = np.random.SeedSequence(entropy=root, spawn_key=tuple(_key_to_int(k) for k in keys))
    return int(ss.generate_state(1, dtype=np.uint64)[0] & 0x7FFF_FFFF_FFFF_FFFF)


def rng(root: int, *keys: object) -> np.random.Generator:
    return np.random.default_rng(derive_seed(root, *keys))


def torch_gen(root: int, *keys: object, device: str | torch.device = "cpu") -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(derive_seed(root, *keys))
    return g


def set_global_determinism(seed: int) -> None:
    """Make PyTorch bit-reproducible for a given seed on the same hardware."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

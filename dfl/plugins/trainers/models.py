"""Model zoo. `mnist_cnn` (McMahan et al. 2017) is the main model; `small_cnn` keeps big sweeps cheap.

No BatchNorm anywhere: running statistics would turn into a second, non-gradient
quantity to average and would leak per-client data statistics. The `*_gn_*` / `femnist_cnn`
models use GroupNorm instead, which has only affine parameters (so the flat parameter vector is
the whole state), is per-sample (vmap / functional_call friendly) and is the usual choice for
non-IID FL.
"""

from __future__ import annotations

from collections.abc import Callable

from torch import nn


def mnist_cnn(in_ch: int = 1, num_classes: int = 10) -> nn.Module:
    """The CNN from McMahan et al. 2017 (about 1.66M parameters on 28x28 input)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
        nn.Linear(512, num_classes),
    )


def small_cnn(in_ch: int = 1, num_classes: int = 10) -> nn.Module:
    """A cheap CNN (about 0.1M parameters) for large emulation sweeps."""
    return nn.Sequential(
        nn.Conv2d(in_ch, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
        nn.Linear(64, num_classes),
    )


def cifar_cnn(in_ch: int = 3, num_classes: int = 10) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
        nn.Linear(128, num_classes),
    )


def cifar_gn_cnn(in_ch: int = 3, num_classes: int = 10) -> nn.Module:
    """cifar_cnn with a GroupNorm(8) after every convolution (about 0.19M parameters)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
        nn.Linear(128, num_classes),
    )


def femnist_cnn(in_ch: int = 1, num_classes: int = 62) -> nn.Module:
    """LEAF-style FEMNIST CNN on 28x28 input, with GroupNorm (about 0.87M parameters)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 5, padding=2), nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 5, padding=2), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
        nn.Linear(256, num_classes),
    )


MODELS: dict[str, Callable[..., nn.Module]] = {
    "mnist_cnn": mnist_cnn,
    "small_cnn": small_cnn,
    "cifar_cnn": cifar_cnn,
    "cifar_gn_cnn": cifar_gn_cnn,
    "femnist_cnn": femnist_cnn,
}


def build_model(name: str, in_ch: int, num_classes: int) -> nn.Module:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](in_ch=in_ch, num_classes=num_classes)

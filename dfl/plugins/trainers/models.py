"""Model zoo. `mnist_cnn` (McMahan et al. 2017) is the main model; `small_cnn` keeps big sweeps cheap.

No BatchNorm anywhere: running statistics would turn into a second, non-gradient
quantity to average and would leak per-client data statistics.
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


MODELS: dict[str, Callable[..., nn.Module]] = {
    "mnist_cnn": mnist_cnn,
    "small_cnn": small_cnn,
    "cifar_cnn": cifar_cnn,
}


def build_model(name: str, in_ch: int, num_classes: int) -> nn.Module:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](in_ch=in_ch, num_classes=num_classes)

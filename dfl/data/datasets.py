"""Dataset loading into plain tensors.

The course will supply a classifier and dataset; until then the spec runs use
MNIST / FashionMNIST / CIFAR-10 from torchvision. Adding the supplied dataset
means adding one loader to LOADERS. Everything else reads `dataset.name` from config.
FEMNIST (`femnist`, `femnist<K>`) is the natural non-IID dataset and lives in dfl.data.femnist.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# DFL_DATA lets several checkouts (e.g. git worktrees) share one dataset cache.
DATA_ROOT = Path(os.environ.get("DFL_DATA", Path(__file__).resolve().parents[2] / "datasets"))


@dataclass(frozen=True)
class TensorDataset:
    name: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    num_classes: int

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(self.x_train.shape[1:])

    def to(self, device: str | torch.device) -> TensorDataset:
        return TensorDataset(
            self.name,
            self.x_train.to(device),
            self.y_train.to(device),
            self.x_test.to(device),
            self.y_test.to(device),
            self.num_classes,
        )


CIFAR10_HF = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{split}-00000-of-00001.parquet"


def _cifar10_hf(split: str) -> tuple[np.ndarray, np.ndarray]:
    """CIFAR-10 split from the HF mirror as (uint8 [N,32,32,3], int64 labels); same class order as torchvision."""
    import io
    import urllib.request

    import pyarrow.parquet as pq
    from PIL import Image

    path = DATA_ROOT / "raw" / f"cifar10_{split}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(CIFAR10_HF.format(split=split), timeout=60) as r, tmp.open("wb") as f:  # noqa: S310
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(path)
    t = pq.read_table(path).to_pydict()
    x = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB"), dtype=np.uint8) for d in t["img"]])
    return x, np.asarray(t["label"], dtype=np.int64)


def _torchvision(name: str, mean: tuple[float, ...], std: tuple[float, ...]) -> TensorDataset:
    import torchvision

    cache = DATA_ROOT / f"{name}.pt"
    if cache.exists():
        d = torch.load(cache)
        return TensorDataset(name, d["xtr"], d["ytr"], d["xte"], d["yte"], d["nc"])

    raw = DATA_ROOT / "raw"

    def from_torchvision() -> tuple[tuple, tuple]:
        cls = {"mnist": torchvision.datasets.MNIST,
               "fmnist": torchvision.datasets.FashionMNIST,
               "cifar10": torchvision.datasets.CIFAR10}[name]
        tr = cls(raw, train=True, download=True)
        te = cls(raw, train=False, download=True)
        return (tr.data, tr.targets), (te.data, te.targets)

    if name == "cifar10":  # cs.toronto.edu (torchvision's host) is often very slow or truncates; HF has the same data
        try:
            tr, te = _cifar10_hf("train"), _cifar10_hf("test")
        except Exception as e:
            print(f"Hugging Face CIFAR-10 mirror failed ({e!r}); using torchvision", flush=True)
            tr, te = from_torchvision()
    else:
        tr, te = from_torchvision()

    def to_tensor(ds) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.as_tensor(ds[0])
        if x.ndim == 3:  # N,H,W grayscale
            x = x.unsqueeze(1)
        else:  # N,H,W,C
            x = x.permute(0, 3, 1, 2)
        x = x.float().div(255.0)
        m = torch.tensor(mean).view(1, -1, 1, 1)
        s = torch.tensor(std).view(1, -1, 1, 1)
        return ((x - m) / s).contiguous(), torch.as_tensor(ds[1], dtype=torch.long)

    xtr, ytr = to_tensor(tr)
    xte, yte = to_tensor(te)
    nc = int(ytr.max()) + 1
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    torch.save({"xtr": xtr, "ytr": ytr, "xte": xte, "yte": yte, "nc": nc}, cache)
    return TensorDataset(name, xtr, ytr, xte, yte, nc)


LOADERS = {
    "mnist": lambda: _torchvision("mnist", (0.1307,), (0.3081,)),
    "fmnist": lambda: _torchvision("fmnist", (0.2860,), (0.3530,)),
    "cifar10": lambda: _torchvision("cifar10", (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


def load_dataset(name: str) -> TensorDataset:
    if name.startswith("femnist"):  # femnist, femnist<K>: K writers (see dfl.data.femnist)
        from dfl.data.femnist import load_femnist

        return load_femnist(name)
    if name not in LOADERS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(LOADERS)}")
    return LOADERS[name]()

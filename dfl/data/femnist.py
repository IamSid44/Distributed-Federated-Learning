"""FEMNIST (LEAF): handwritten characters, 62 classes, grouped by writer, i.e. natural non-IID.

Source: the `flwrlabs/femnist` dataset on the Hugging Face hub (BSD-2, LEAF's FEMNIST as one
parquet file: 814,277 28x28 images, 3,597 writers). It is fetched over plain HTTP and read with
pyarrow + PIL, both already dependencies of the project; no `datasets` library is needed.

    python -m dfl.data.femnist            # download, decode and cache (about 200 MB download)

Every writer is held out 10% of their samples for the (pooled) test set, chosen by a fixed seed.
Writers are numbered by the order of sha256(writer id), so "the first K writers" is a fixed,
arbitrary subset. Dataset names: `femnist` (all writers) or `femnist<K>` (K writers, e.g.
`femnist400`). The split kind `natural` (dfl.data.split) makes each client one or more writers.

Cache: <DATA_ROOT>/femnist/femnist.npz (uint8 images, labels, writer numbers, normalisation stats).
"""

from __future__ import annotations

import hashlib
import io
import re
import urllib.request
from pathlib import Path

import numpy as np
import torch

from dfl.data.datasets import DATA_ROOT, TensorDataset

URL = "https://huggingface.co/datasets/flwrlabs/femnist/resolve/main/data/train-00000-of-00001.parquet"
NUM_CLASSES = 62
TEST_FRAC = 0.1
_NAME = re.compile(r"^femnist(\d+)?$")


def cache_path() -> Path:
    return DATA_ROOT / "femnist" / "femnist.npz"


def parse_name(name: str) -> int | None:
    """'femnist' -> None (all writers), 'femnist400' -> 400."""
    m = _NAME.match(name)
    if m is None:
        raise KeyError(f"not a FEMNIST dataset name: {name!r}")
    return int(m.group(1)) if m.group(1) else None


def writer_rank(writer_ids: list[str]) -> dict[str, int]:
    """Writer id -> number, ordered by sha256 of the id (a fixed pseudo-random order)."""
    order = sorted(set(writer_ids), key=lambda w: hashlib.sha256(w.encode()).hexdigest())
    return {w: i for i, w in enumerate(order)}


def build_arrays(
    images: np.ndarray, labels: np.ndarray, writers: list[str], test_frac: float = TEST_FRAC, seed: int = 0
) -> dict[str, np.ndarray]:
    """Per-writer train/test split of raw samples. Pure function (the unit tests use it directly).

    images: uint8 [N, 28, 28]; labels: [N]; writers: N writer-id strings.
    A writer with fewer than 1/test_frac samples contributes only to train.
    """
    rank = writer_rank(writers)
    w = np.array([rank[x] for x in writers], dtype=np.int32)
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(w), dtype=bool)
    order = np.argsort(w, kind="stable")
    bounds = np.flatnonzero(np.diff(w[order])) + 1
    for rows in np.split(order, bounds):
        n_test = int(round(test_frac * len(rows)))
        if n_test:
            is_test[rng.choice(rows, size=n_test, replace=False)] = True
    tr = ~is_test
    hist = np.bincount(images[tr].ravel(), minlength=256).astype(np.float64)  # moments without a float copy
    levels = np.arange(256) / 255.0
    mean = float((hist * levels).sum() / hist.sum())
    std = float(np.sqrt((hist * (levels - mean) ** 2).sum() / hist.sum()))
    return {
        "xtr": images[tr][:, None], "ytr": labels[tr].astype(np.uint8), "wtr": w[tr],
        "xte": images[is_test][:, None], "yte": labels[is_test].astype(np.uint8), "wte": w[is_test],
        "mean": np.float32(mean), "std": np.float32(std),
    }


def _download(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"downloading FEMNIST (about 200 MB) from {URL}", flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "dfl-femnist-loader"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as f:  # noqa: S310
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def _read_parquet(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    try:
        import pyarrow.parquet as pq
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError("FEMNIST needs pyarrow and pillow (pip install pyarrow pillow)") from e
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    label_col = "character" if "character" in names else "label"
    imgs, labels, writers = [], [], []
    for batch in pf.iter_batches(batch_size=20000, columns=["image", "writer_id", label_col]):
        d = batch.to_pydict()
        for im, wid, lab in zip(d["image"], d["writer_id"], d[label_col], strict=True):
            a = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("L"), dtype=np.uint8)
            imgs.append(a)
            writers.append(wid)
            labels.append(lab)
    return np.stack(imgs), np.asarray(labels), writers


def prepare(force: bool = False) -> Path:
    """Download (if needed) and decode FEMNIST into the npz cache; returns its path."""
    out = cache_path()
    if out.exists() and not force:
        return out
    raw = out.parent / "femnist.parquet"
    if not raw.exists():
        _download(raw)
    images, labels, writers = _read_parquet(raw)
    arrays = build_arrays(images, labels, writers)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    return out


def _load_arrays() -> dict[str, np.ndarray]:
    return dict(np.load(prepare()))


def _subset(w: np.ndarray, max_writers: int | None) -> np.ndarray:
    return np.ones(len(w), dtype=bool) if max_writers is None else w < max_writers


def train_groups(name: str) -> np.ndarray:
    """Writer number of every training sample of dataset `name`, aligned with its x_train."""
    k = parse_name(name)
    with np.load(prepare()) as z:
        w = z["wtr"]
    return w[_subset(w, k)]


def load_femnist(name: str = "femnist") -> TensorDataset:
    k = parse_name(name)
    a = _load_arrays()
    tr, te = _subset(a["wtr"], k), _subset(a["wte"], k)
    mean, std = float(a["mean"]), float(a["std"])

    def norm(x: np.ndarray) -> torch.Tensor:
        return ((torch.from_numpy(x).float() / 255.0 - mean) / std).contiguous()

    return TensorDataset(name, norm(a["xtr"][tr]), torch.from_numpy(a["ytr"][tr].astype(np.int64)),
                         norm(a["xte"][te]), torch.from_numpy(a["yte"][te].astype(np.int64)), NUM_CLASSES)


if __name__ == "__main__":
    ds = load_femnist("femnist")
    print(f"{len(ds.y_train)} train / {len(ds.y_test)} test samples, {len(np.unique(train_groups('femnist')))} writers")

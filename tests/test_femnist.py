"""FEMNIST pipeline on a tiny synthetic writer dataset (no download)."""

import numpy as np
import pytest
import torch

from dfl.data import femnist, split
from dfl.plugins.trainers.models import build_model


def _raw(n_writers=12, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(20, 50, size=n_writers)
    writers = [f"f{w:04d}_{w % 3}" for w, s in enumerate(sizes) for _ in range(s)]
    n = len(writers)
    images = rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)
    labels = rng.integers(0, 62, size=n)
    return images, labels, writers, sizes


def test_build_arrays_holds_out_per_writer_and_is_deterministic():
    images, labels, writers, sizes = _raw()
    a = femnist.build_arrays(images, labels, writers)
    b = femnist.build_arrays(images, labels, writers)
    assert a["xtr"].shape[1:] == (1, 28, 28) and a["xtr"].dtype == np.uint8
    assert len(a["ytr"]) + len(a["yte"]) == len(labels)
    assert set(np.unique(a["wte"])) == set(np.unique(a["wtr"]))  # every writer is in both
    assert np.array_equal(a["wtr"], b["wtr"]) and np.array_equal(a["xte"], b["xte"])
    frac = len(a["yte"]) / len(labels)
    assert 0.07 < frac < 0.13
    assert 0 < float(a["mean"]) < 1 and float(a["std"]) > 0


def test_writer_rank_is_stable_and_dense():
    r = femnist.writer_rank(["b", "a", "b", "c"])
    assert sorted(r.values()) == [0, 1, 2]
    assert r == femnist.writer_rank(["c", "b", "a"])


def test_parse_name():
    assert femnist.parse_name("femnist") is None
    assert femnist.parse_name("femnist400") == 400
    with pytest.raises(KeyError):
        femnist.parse_name("cifar10")


def test_natural_split_on_synthetic_femnist_groups():
    images, labels, writers, _ = _raw()
    a = femnist.build_arrays(images, labels, writers)
    s = split.make_split({"kind": "natural", "writers_per_client": 2}, a["ytr"], 5,
                         np.random.default_rng(0), a["wtr"])
    assert s.n_clients == 5
    for ix in s.indices:
        assert len(np.unique(a["wtr"][ix])) == 2


def test_subset_keeps_first_writers():
    w = np.array([0, 1, 2, 2, 5, 7])
    assert femnist._subset(w, None).all()
    assert femnist._subset(w, 3).tolist() == [True, True, True, True, False, False]


@pytest.mark.parametrize("name,shape,classes", [("cifar_gn_cnn", (3, 32, 32), 10), ("femnist_cnn", (1, 28, 28), 62)])
def test_group_norm_models_forward_and_have_no_buffers(name, shape, classes):
    m = build_model(name, shape[0], classes)
    assert len(list(m.buffers())) == 0
    out = m(torch.zeros(2, *shape))
    assert out.shape == (2, classes)
    assert any(isinstance(x, torch.nn.GroupNorm) for x in m.modules())

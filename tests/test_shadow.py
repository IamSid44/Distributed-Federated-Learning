"""Shadow-model membership inference (E9, dfl.privacy.shadow) on a tiny synthetic dataset."""

from __future__ import annotations

import json

import numpy as np
import torch
import yaml

from dfl.common.flat import flatten_state
from dfl.common.serialize import vector_to_bytes
from dfl.config import load_config
from dfl.data.datasets import TensorDataset
from dfl.privacy import shadow


def _synthetic(channels: int = 1, side: int = 28, classes: int = 10, n_train: int = 200,
               n_test: int = 200) -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(classes, channels, side, side, generator=g)
    ytr = torch.randint(0, classes, (n_train,), generator=g)
    yte = torch.randint(0, classes, (n_test,), generator=g)
    xtr = centers[ytr] + 1.5 * torch.randn(n_train, channels, side, side, generator=g)
    xte = centers[yte] + 1.5 * torch.randn(n_test, channels, side, side, generator=g)
    return TensorDataset("synthetic", xtr, ytr, xte, yte, classes)


def test_features_shape_and_ranges():
    ds = _synthetic(n_train=20, n_test=20)
    m = shadow.build_model("small_cnn", 1, 10)
    f = shadow.features(m, ds.x_test, ds.y_test)
    assert f.shape == (20, 6)
    assert (f[:, :3] >= 0).all() and (f[:, :3] <= 1).all() and (f[:, 0] >= f[:, 1]).all()
    assert (f[:, 3] >= 0).all()  # cross-entropy


def test_attack_model_separates_obvious_members():
    g = torch.Generator().manual_seed(1)
    members = torch.randn(200, 6, generator=g) + 2.0
    others = torch.randn(200, 6, generator=g)
    _, _, _, a = shadow.fit_attack(torch.cat([members, others]), torch.cat([torch.ones(200), torch.zeros(200)]))
    assert a > 0.9


def _target_run(root, name: str, ds: TensorDataset, model_name: str, extra: list[str]) -> None:
    cfg = load_config(None, [f"name={name}", "seed=0", "clients.n=4", "split.kind=iid",
                             f"train.model={model_name}", *extra])
    d = root / f"20260101-000000-abcd_{name}_s0"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "meta.json").write_text(json.dumps({"final_test_acc": 0.5, "epsilon": 3.0}))
    torch.manual_seed(0)
    m = shadow.build_model(model_name, ds.input_shape[0], ds.num_classes)
    (d / "final_model.safetensors").write_bytes(vector_to_bytes(flatten_state(m)))


def test_target_runs_filters_by_prefix_and_only(tmp_path):
    ds = _synthetic(n_train=40, n_test=40)
    for name in ("e9_c20_central_s0.3", "e9_c100_central_s0.3", "cifar_e9_c20_central_s0.3", "e8_x"):
        _target_run(tmp_path, name, ds, "small_cnn", [])
    names = [rc["name"] for _, rc in shadow.target_runs("e9", root=tmp_path)]
    assert sorted(names) == ["e9_c100_central_s0.3", "e9_c20_central_s0.3"]
    assert [rc["name"] for _, rc in shadow.target_runs("e9", ["c20"], root=tmp_path)] == ["e9_c20_central_s0.3"]
    assert [rc["name"] for _, rc in shadow.target_runs("cifar_e9", root=tmp_path)] == ["cifar_e9_c20_central_s0.3"]


def test_attack_end_to_end_on_rgb_data(tmp_path):
    # 3-channel inputs, the CIFAR architecture: nothing is MNIST-specific
    ds = _synthetic(channels=3, side=32, n_train=120, n_test=120)
    _target_run(tmp_path, "cifar_e9_c20_central_s0.3", ds, "cifar_gn_cnn", ["dataset.name=cifar10"])
    targets = shadow.target_runs("cifar_e9", root=tmp_path)
    rows, shadow_auc = shadow.attack(targets, ds, torch.device("cpu"), shadows=2, epochs=1, n=20, lr=0.05)
    assert 0.0 <= shadow_auc <= 1.0
    assert len(rows) == 1 and rows[0]["name"] == "cifar_e9_c20_central_s0.3"
    assert 0.0 <= rows[0]["shadow_auc"] <= 1.0 and np.isfinite(rows[0]["shadow_auc"])
    assert rows[0]["epsilon"] == 3.0 and rows[0]["sigma"] is not None

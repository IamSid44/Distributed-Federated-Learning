"""Batched (vmap) emulation matches the sequential SGDTrainer (WP7)."""

from __future__ import annotations

import logging

import pytest
import torch
from torch import nn

from dfl.config import load_config
from dfl.data.datasets import TensorDataset
from dfl.emulation import sync
from dfl.emulation.batched import BatchedTrainer
from dfl.interfaces import RoundContext, Shard
from dfl.plugins.trainers import models
from dfl.plugins.trainers.sgd import SGDTrainer

RTOL, ATOL = 1e-4, 1e-5


def tiny_mlp(in_ch: int = 1, num_classes: int = 10) -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(in_ch * 28 * 28, 32), nn.Tanh(), nn.Linear(32, num_classes))


def tiny_gn_cnn(in_ch: int = 1, num_classes: int = 10) -> nn.Module:
    return nn.Sequential(nn.Conv2d(in_ch, 8, 3, padding=1), nn.GroupNorm(2, 8), nn.ReLU(), nn.MaxPool2d(4),
                         nn.Flatten(), nn.Linear(8 * 7 * 7, num_classes))


def bn_cnn(in_ch: int = 1, num_classes: int = 10) -> nn.Module:
    return nn.Sequential(nn.Conv2d(in_ch, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(),
                         nn.Linear(4 * 28 * 28, num_classes))


@pytest.fixture(autouse=True)
def _extra_models(monkeypatch):
    monkeypatch.setitem(models.MODELS, "tiny_mlp", tiny_mlp)
    monkeypatch.setitem(models.MODELS, "tiny_gn_cnn", tiny_gn_cnn)
    monkeypatch.setitem(models.MODELS, "bn_cnn", bn_cnn)


def _shards(sizes: list[int], seed: int = 0) -> list[Shard]:
    g = torch.Generator().manual_seed(seed)
    return [Shard(f"c{i:03d}", torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g))
            for i, n in enumerate(sizes)]


def _train_cfg(model: str, **kw) -> dict:
    cfg = {"model": model, "local_epochs": 2, "batch_size": 8, "lr": 0.05, "momentum": 0.0,
           "weight_decay": 0.0, "prox_mu": 0.0, "max_local_steps": None, "eval_batch_size": 64}
    cfg.update(kw)
    return cfg


SIZES = [5, 17, 33, 40, 8, 1, 0, 24]  # partial last batches, a single sample, an empty shard


@pytest.mark.parametrize("model", ["tiny_mlp", "small_cnn", "tiny_gn_cnn"])
@pytest.mark.parametrize("opts", [
    {},
    {"momentum": 0.9},
    {"prox_mu": 0.1},
    {"momentum": 0.9, "prox_mu": 0.1, "weight_decay": 1e-3},
    {"momentum": 0.5, "max_local_steps": 3},
])
def test_train_many_matches_sequential(model, opts):
    tc = _train_cfg(model, **opts)
    trainer = SGDTrainer(tc, 1, 10, "cpu")
    start = trainer.init_model(0)
    shards = _shards(SIZES)
    ctxs = [RoundContext(3, 7, start, {}, client_id=s.client_id, n_samples=len(s)) for s in shards]
    bt = BatchedTrainer(trainer, chunk=3)  # several chunks, uneven within each
    deltas, ns, losses = bt.train_many(start, shards, ctxs)
    assert deltas.shape == (len(shards), start.numel())
    for i, (s, ctx) in enumerate(zip(shards, ctxs, strict=True)):
        d, n, loss = trainer.train(start, s, ctx)
        assert ns[i] == n
        assert torch.allclose(deltas[i], d, rtol=RTOL, atol=ATOL), (i, float((deltas[i] - d).abs().max()))
        assert losses[i] == pytest.approx(loss, rel=RTOL, abs=ATOL)


@pytest.mark.skipif("cifar_gn_cnn" not in models.MODELS, reason="GroupNorm CIFAR model not available")
def test_cifar_groupnorm_model_matches_sequential():
    trainer = SGDTrainer(_train_cfg("cifar_gn_cnn", momentum=0.9, prox_mu=0.01), 3, 10, "cpu")
    assert BatchedTrainer.maybe(trainer) is not None
    g = torch.Generator().manual_seed(2)
    shards = [Shard(f"c{i:03d}", torch.randn(n, 3, 32, 32, generator=g), torch.randint(0, 10, (n,), generator=g))
              for i, n in enumerate([20, 9, 13])]
    start = trainer.init_model(0)
    ctxs = [RoundContext(0, 0, start, {}, client_id=s.client_id) for s in shards]
    deltas, _, _ = BatchedTrainer(trainer).train_many(start, shards, ctxs)
    for i, (s, ctx) in enumerate(zip(shards, ctxs, strict=True)):
        assert torch.allclose(deltas[i], trainer.train(start, s, ctx)[0], rtol=RTOL, atol=ATOL)


def test_train_many_per_client_start_and_evaluate_many():
    trainer = SGDTrainer(_train_cfg("tiny_mlp", momentum=0.9), 1, 10, "cpu")
    shards = _shards([12, 30, 7])
    starts = torch.stack([trainer.init_model(s) for s in range(3)])
    ctxs = [RoundContext(1, 0, starts[i], {}, client_id=s.client_id) for i, s in enumerate(shards)]
    bt = BatchedTrainer(trainer, chunk=256)
    deltas, _, _ = bt.train_many(starts, shards, ctxs)
    for i in range(3):
        d, _, _ = trainer.train(starts[i], shards[i], ctxs[i])
        assert torch.allclose(deltas[i], d, rtol=RTOL, atol=ATOL)
    test = _shards([150], seed=1)[0]
    many = bt.evaluate_many(starts + deltas, test.x, test.y)
    for i in range(3):
        one = trainer.evaluate(starts[i] + deltas[i], test.x, test.y)
        assert many[i]["loss"] == pytest.approx(one["loss"], rel=RTOL)
        assert many[i]["accuracy"] == one["accuracy"]


def test_batchnorm_falls_back_with_warning(caplog):
    trainer = SGDTrainer(_train_cfg("bn_cnn"), 1, 10, "cpu")
    with caplog.at_level(logging.WARNING):
        assert BatchedTrainer.maybe(trainer) is None
    assert "falling back" in caplog.text
    with pytest.raises(ValueError):
        BatchedTrainer(trainer)


# ---------------------------------------------------------------------- full emulation
def _synthetic(name: str = "mnist") -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 1, 28, 28, generator=g)
    ytr, yte = torch.randint(0, 10, (600,), generator=g), torch.randint(0, 10, (200,), generator=g)
    xtr = centers[ytr] + 0.8 * torch.randn(600, 1, 28, 28, generator=g)
    xte = centers[yte] + 0.8 * torch.randn(200, 1, 28, 28, generator=g)
    return TensorDataset(name, xtr, ytr, xte, yte, 10)


def _run(overrides: list[str], batched: bool, monkeypatch) -> tuple[sync.Federation, list[dict]]:
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    base = ["device=cpu", "rounds=2", "clients.n=8", "round.min_participants=4", "split.kind=quantity",
            "split.beta=1.0", "train.model=small_cnn", "train.batch_size=16", "train.local_epochs=2",
            "train.momentum=0.5", "eval.every=1", f"emulation.batched={str(batched).lower()}",
            "emulation.chunk=3"]
    fed = sync.Federation(load_config(None, base + overrides))
    assert (fed.batched is not None) == batched
    rows: list[dict] = []
    fed.run(rows.append)
    return fed, rows


@pytest.mark.parametrize("overrides", [
    [],
    ["train.prox_mu=0.05", "dp.mode=clip", "dp.clip=0.5", "sim.dropout_prob=0.2"],
    ["attack.name=adaptive", "attack.fraction=0.25", "aggregation.group_size=2"],
    ["attack.name=alie", "attack.fraction=0.25", "aggregation.aggregator=median"],
])
def test_emulation_batched_matches_sequential(overrides, monkeypatch):
    seq, rows_s = _run(overrides, False, monkeypatch)
    bat, rows_b = _run(overrides, True, monkeypatch)
    assert [r["outcome"] for r in rows_s] == [r["outcome"] for r in rows_b]
    # Per-client deltas agree to ~1e-7, but local SGD through ReLU/max-pool kinks occasionally turns such a
    # difference into ~1e-3 for one client (the sequential trainer does the same under a 1e-7 perturbation
    # of its start model), so whole runs are compared by relative error and accuracy, not elementwise.
    rel = float((seq.global_model - bat.global_model).norm() / seq.global_model.norm())
    assert rel < 2e-2, rel
    for a, b in zip(rows_s, rows_b, strict=True):
        assert a["accepted"] == b["accepted"]
        assert a["groups"] == b["groups"] and a["poisoned_groups"] == b["poisoned_groups"]
        assert abs(a["test_acc"] - b["test_acc"]) <= 0.05  # 200 test samples, 2 rounds in
        assert a["train_loss"] == pytest.approx(b["train_loss"], rel=1e-2)


def test_poisoned_groups_metric(monkeypatch):
    fed, rows = _run(["attack.name=sign_flip", "attack.fraction=0.25", "aggregation.group_size=2",
                      "aggregation.aggregator=median"], False, monkeypatch)
    for row in rows:
        assert row["groups"] == row["accepted"] // 2
        assert 1 <= row["poisoned_groups"] <= min(row["malicious"], row["groups"])
    last = rows[-1]
    assert sum(any(m in fed.malicious for m in grp) for grp in fed.last_groups) == last["poisoned_groups"]

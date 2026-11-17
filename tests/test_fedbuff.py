"""FedBuff (E11) like-for-like with the synchronous Federation."""

import pytest
import torch

from dfl.config import load_config
from dfl.data.datasets import TensorDataset
from dfl.emulation import fedbuff, sync

BASE = ["device=cpu", "clients.n=4", "round.min_participants=1", "train.model=small_cnn", "train.local_epochs=1",
        "eval.every=1", "async.enabled=true", "async.concurrency=4", "async.buffer=4", "rounds=3"]


def _synthetic(name: str = "mnist") -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 1, 28, 28, generator=g)
    ytr, yte = torch.randint(0, 10, (400,), generator=g), torch.randint(0, 10, (100,), generator=g)
    return TensorDataset(name, centers[ytr] + 0.8 * torch.randn(400, 1, 28, 28, generator=g), ytr,
                         centers[yte] + 0.8 * torch.randn(100, 1, 28, 28, generator=g), yte, 10)


def _fed(monkeypatch, overrides=(), fake_deltas=False):
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    fed = fedbuff.FedBuff(load_config(None, [*BASE, *overrides]))
    if fake_deltas:  # client i uploads the constant vector i + 1, so aggregates can be computed by hand
        def train(model, shard, ctx):
            return torch.full_like(model, float(int(shard.client_id[1:]) + 1)), len(shard), 0.5

        fed.trainer.train = train
    rows: list[dict] = []
    fed.run(rows.append)
    return fed, rows


def test_staleness_discount():
    assert fedbuff.staleness_discount(0, 0.5) == 1.0
    assert fedbuff.staleness_discount(3, 0.5) == pytest.approx(0.5)
    assert fedbuff.staleness_discount(7, 0.0) == 1.0


def test_async_supports_central_dp_only():
    # from the deploy-mode branch's mode-matrix test: distributed noise has no fixed cohort to size it for
    with pytest.raises(ValueError, match="async"):
        load_config(None, ["async.enabled=true", "dp.mode=distributed"])
    load_config(None, ["async.enabled=true", "dp.mode=central", "dp.sigma=1.0"])


def test_step_equals_fedavg_over_the_buffer(monkeypatch):
    # all four clients start at version 0 and arrive before the first step: tau = 0, so the step is the
    # sample-weighted FedAvg of their updates, exactly the synchronous rule
    fed, rows = _fed(monkeypatch, ["async.staleness_exponent=0.5"], fake_deltas=True)
    sizes = torch.tensor([len(c.shard) for c in fed.clients], dtype=torch.float64)
    expected = float((sizes * torch.arange(1, 5, dtype=torch.float64)).sum() / sizes.sum())
    first = rows[0]
    assert first["staleness_max"] == 0 and first["accepted"] == 4 and first["outcome"] == "commit"
    init = sync.Federation(load_config(None, [*BASE])).global_model
    # recompute the model after step 1 from the logged hash path: replay by hand
    from dfl.common.hashing import tensor_hash

    assert first["model_sha256"] == tensor_hash(init + torch.full_like(init, expected))


def test_uniform_weighting_and_staleness_discount(monkeypatch):
    fed, rows = _fed(monkeypatch, ["aggregation.weighting=uniform", "async.buffer=2", "async.concurrency=3",
                                   "async.staleness_exponent=1.0", "rounds=4"], fake_deltas=True)
    assert len(rows) == 4 and all(r["accepted"] == 2 for r in rows)
    assert max(r["staleness_max"] for r in rows) >= 1  # concurrency 3 > buffer 2: some updates are stale
    assert fed.staleness_hist and sum(fed.staleness_hist) >= 8
    assert {"bytes_down", "bytes_up", "round_time_s", "update_norm_median", "dropped", "train_loss",
            "test_acc"} <= set(rows[0])


def test_deterministic(monkeypatch):
    a, _ = _fed(monkeypatch)
    b, _ = _fed(monkeypatch)
    assert torch.equal(a.global_model, b.global_model)


def test_dropout_loses_jobs_but_progress_continues(monkeypatch):
    fed, rows = _fed(monkeypatch, ["sim.dropout_prob=0.5", "rounds=3"])
    assert len(rows) == 3
    assert sum(r["dropped"] for r in rows) > 0
    assert all(r["cohort"] == r["accepted"] + r["dropped"] for r in rows)
    clean = _fed(monkeypatch, ["rounds=3"])[1]
    assert all(r["dropped"] == 0 for r in clean)
    # a lost job never uploads: bytes up count only the accepted updates
    assert all(r["bytes_up"] == r["accepted"] * fed.model_bytes for r in rows)


def test_crashed_client_is_never_picked_again(monkeypatch):
    fed, rows = _fed(monkeypatch, ["sim.crash={1: 0}", "async.concurrency=3", "async.buffer=3", "rounds=3"])
    assert fed.by_id["c001"].known_dead
    assert "c001" not in fed.participants and len(rows) == 3


def test_all_clients_crashed_stalls(monkeypatch):
    fed, rows = _fed(monkeypatch, ["sim.crash={0: 0, 1: 0, 2: 0, 3: 0}", "rounds=2"])
    assert rows == [] and fed.stalled


def test_dp_clip_and_central_noise_are_applied(monkeypatch):
    fed, rows = _fed(monkeypatch, ["dp.mode=central", "dp.clip=0.01", "dp.sigma=0.1", "rounds=2"])
    assert 0.0 < rows[0]["clipped_frac"] <= 1.0
    plain, _ = _fed(monkeypatch, ["dp.mode=clip", "dp.clip=0.01", "rounds=2"])
    assert not torch.equal(fed.global_model, plain.global_model)  # the server noise changed the model


def test_attackers_are_rejected(monkeypatch):
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    with pytest.raises(ValueError, match="Byzantine"):
        fedbuff.FedBuff(load_config(None, [*BASE, "attack.name=sign_flip", "attack.fraction=0.25"]))

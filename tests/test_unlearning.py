"""E12 unlearning: local epochs come from the config; rollback uses the logged committed rounds."""

import inspect
import json
from types import SimpleNamespace

import pytest
import torch

from dfl import unlearning
from dfl.data.datasets import TensorDataset
from dfl.emulation import sync
from dfl.runs import Run


def test_rollback_point_with_no_aborts():
    ck = {r: torch.zeros(1) for r in range(10)}
    assert unlearning.rollback_point(ck, 4) == (4, 4)


def test_rollback_point_reads_the_commit_log_not_the_round_id():
    # rounds 1, 2 and 5 aborted: 7 attempts so far but only 4 commits before round id 7
    ck = {r: torch.zeros(1) for r in (0, 3, 4, 6, 8, 9)}
    assert unlearning.rollback_point(ck, 7) == (8, 4)  # first committed round >= 7 is 8; commits before 7: 0, 3, 4, 6
    assert unlearning.rollback_point(ck, 3) == (3, 1)


def test_rollback_point_needs_a_committed_round_after_join():
    with pytest.raises(ValueError, match="nothing to roll back"):
        unlearning.rollback_point({0: torch.zeros(1), 1: torch.zeros(1)}, 5)


def test_samples_per_round_scales_with_epochs_and_skips_excluded():
    fed = SimpleNamespace(clients=[SimpleNamespace(shard=range(10), excluded=False),
                                   SimpleNamespace(shard=range(30), excluded=False),
                                   SimpleNamespace(shard=range(99), excluded=True)])
    assert unlearning.samples_per_round(fed, 1) == 40
    assert unlearning.samples_per_round(fed, 3) == 120


def test_no_hardcoded_epoch_count_left():
    src = inspect.getsource(unlearning.run_seed)
    assert "per_round_samples(fed_r, 2)" not in src and "committed - join" not in src
    assert 'cfg["train"]["local_epochs"]' in src


def _synthetic(name: str = "mnist") -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 1, 28, 28, generator=g)
    ytr, yte = torch.randint(0, 10, (320,), generator=g), torch.randint(0, 10, (100,), generator=g)
    return TensorDataset(name, centers[ytr] + 0.8 * torch.randn(320, 1, 28, 28, generator=g), ytr,
                         centers[yte] + 0.8 * torch.randn(100, 1, 28, 28, generator=g), yte, 10)


@pytest.mark.parametrize("epochs", [1, 3])
def test_tiny_run_uses_configured_epochs_and_exact_equals_retrain(epochs, monkeypatch, tmp_path):
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    monkeypatch.setattr(unlearning, "Run", lambda cfg: Run(cfg, root=tmp_path))
    res = unlearning.run_seed(0, ["device=cpu", "clients.n=4", "round.min_participants=2", "rounds=4",
                                  "eval.every=2", "train.batch_size=16", f"train.local_epochs={epochs}",
                                  "unlearning.join=2", "unlearning.outlier_size=8", "name=e12_test"])
    assert res["local_epochs"] == epochs
    retrain = res["retrain"]
    # the forgotten client is excluded: its three peers hold 80 samples each, and train `epochs` epochs per round
    per_round = retrain["client_samples"] // retrain["server_steps"]
    assert per_round == 3 * 80 * epochs
    assert res["rollback"] == {"first_committed_round": 2, "commits_before": 2}
    assert res["exact"]["server_steps"] == 2 and res["exact_equals_retrain"] is True
    assert res["exact"]["client_samples"] == per_round * 2
    saved = json.loads(next(tmp_path.glob("*_e12_test_*")).joinpath("results.json").read_text())
    assert saved["join"] == 2

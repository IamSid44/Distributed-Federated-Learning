"""Modes and the compatibility rules config.validate enforces (F2), plus the F3 / F7 config facts."""

import pytest
import torch

from dfl.config import DEFAULTS, load_config
from dfl.data.datasets import TensorDataset
from dfl.emulation import sync
from dfl.interfaces import Mode, RoundContext
from dfl.plugins import modes


def test_modes_declare_transforms():
    assert issubclass(modes.EmulationMode, Mode) and issubclass(modes.DeploymentMode, Mode)
    assert modes.EmulationMode.compatible_transforms == {"clip", "dp_noise", "quantize"}
    assert "mask" in modes.DeploymentMode.compatible_transforms
    assert set(modes.MODES) == {"emulation", "deployment"}
    assert set(modes.RUNNERS) == {"gossip", "fedlora"}  # separate runners, not Modes


def test_deployment_run_round_is_not_driven_by_callers():
    with pytest.raises(NotImplementedError):
        modes.DeploymentMode().run_round(RoundContext(0, 0, torch.zeros(1), {}))


@pytest.mark.parametrize("agg", ["median", "trimmed_mean", "krum", "multikrum", "normclip"])
def test_robust_aggregator_with_ungrouped_secagg_is_rejected(agg):
    base = [f"aggregation.aggregator={agg}", "secagg.enabled=true", "clients.n=20", "round.min_participants=10"]
    with pytest.raises(ValueError, match="individual updates"):
        load_config(None, base)  # one group for the whole cohort
    with pytest.raises(ValueError, match="individual updates"):
        load_config(None, [*base, "secagg.group_size=20"])  # group as large as the cohort
    cfg = load_config(None, [*base, "secagg.group_size=5"])  # 4 groups: robust rule across group sums
    assert modes.effective_groups(cfg) == 4


def test_cohort_size_counts_for_the_group_count():
    cfg = load_config(None, ["aggregation.aggregator=median", "secagg.enabled=true", "clients.n=100",
                             "round.cohort_size=20", "round.min_participants=10", "secagg.group_size=10"])
    assert modes.effective_groups(cfg) == 2
    with pytest.raises(ValueError, match="individual updates"):
        load_config(None, ["aggregation.aggregator=median", "secagg.enabled=true", "clients.n=100",
                           "round.cohort_size=20", "round.min_participants=10", "secagg.group_size=25"])


def test_fedavg_with_secagg_and_emulated_grouping_are_fine():
    load_config(None, ["secagg.enabled=true"])  # fedavg needs only the sum
    load_config(None, ["aggregation.aggregator=median", "aggregation.group_size=5", "clients.n=20",
                       "round.min_participants=10"])  # E6: emulated groups, no secagg flag


def test_fltrust_is_emulation_only():
    cfg = load_config(None, ["aggregation.aggregator=fltrust"])
    assert modes.modes_for(cfg) == ["emulation"]
    with pytest.raises(ValueError):  # the coordinator has no root update; grouped secagg + fltrust runs nowhere
        load_config(None, ["aggregation.aggregator=fltrust", "secagg.enabled=true", "secagg.group_size=2",
                           "clients.n=6", "round.min_participants=3"])


def test_async_rejects_secagg_and_grouping():
    with pytest.raises(ValueError, match="async"):
        load_config(None, ["async.enabled=true", "secagg.enabled=true"])
    with pytest.raises(ValueError, match="async"):
        load_config(None, ["async.enabled=true", "aggregation.group_size=2"])
    load_config(None, ["async.enabled=true", "dp.mode=clip"])


def test_transforms_required_and_modes_for():
    assert modes.transforms_required(load_config(None)) == set()
    cfg = load_config(None, ["dp.mode=distributed", "dp.sigma=1.0"])
    assert modes.transforms_required(cfg) == {"clip", "dp_noise", "quantize"}
    assert modes.modes_for(cfg) == ["emulation", "deployment"]
    cfg = load_config(None, ["secagg.enabled=true"])
    assert modes.transforms_required(cfg) == {"quantize", "mask"}
    assert modes.modes_for(cfg) == ["deployment"]  # emulation sums groups, it has no masking transform


def test_config_extras_are_hashed_and_validated():
    g = DEFAULTS["gossip"]
    assert {"rewire", "detect_steps", "eval_nodes", "compress_gamma"} <= set(g)
    assert g["churn"]["min_alive"] == 2 and g["churn"]["events"] == []
    from dfl.gossip.dpsgd import EXTRA_DEFAULTS, gossip_cfg

    assert all(g[k] == v for k, v in EXTRA_DEFAULTS.items())  # dpsgd's fallback mirrors the config
    resolved = gossip_cfg(load_config(None))
    assert all(resolved[k] == g[k] for k in gossip_cfg({}))  # config and dpsgd agree on every key dpsgd reads
    assert DEFAULTS["compress"]["rescale"] is None
    load_config(None, ["compress.kind=randk", "compress.rescale=false"])
    with pytest.raises(ValueError, match="rescale"):
        load_config(None, ["compress.rescale=maybe"])
    with pytest.raises(ValueError, match="detect_steps"):
        load_config(None, ["gossip.detect_steps=-1"])


def test_deployment_clients_default_to_cpu():
    assert DEFAULTS["deploy"]["client_device"] == "cpu"  # F7: many client processes must not share one small GPU


def _synthetic(name: str = "mnist") -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 1, 28, 28, generator=g)
    ytr, yte = torch.randint(0, 10, (600,), generator=g), torch.randint(0, 10, (200,), generator=g)
    xtr = centers[ytr] + 0.8 * torch.randn(600, 1, 28, 28, generator=g)
    xte = centers[yte] + 0.8 * torch.randn(200, 1, 28, 28, generator=g)
    return TensorDataset(name, xtr, ytr, xte, yte, 10)


BASE = ["device=cpu", "clients.n=4", "round.min_participants=2", "train.model=small_cnn", "train.local_epochs=1"]


def test_emulation_mode_wraps_a_round(monkeypatch):
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    cfg = load_config(None, [*BASE, "rounds=2"])
    fed = sync.Federation(cfg)
    res = modes.EmulationMode(fed).run_round(RoundContext(0, 0, fed.global_model, cfg))
    assert res.committed and res.round_id == 0 and res.accepted and res.metrics["accepted"] == 4
    with pytest.raises(RuntimeError):
        modes.EmulationMode().run_round(RoundContext(0, 0, fed.global_model, cfg))


# ---------------------------------------------------------------------- F3: FLTrust root set
def test_fltrust_root_is_disjoint_from_client_shards_and_evaluation(monkeypatch):
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    fed = sync.Federation(load_config(None, [*BASE, "aggregation.aggregator=fltrust", "aggregation.root_size=30"]))
    full = _synthetic()
    assert len(fed.root) == 30 and len(fed.ds.y_test) == 170  # carved out of the test set, so out of evaluation

    def sums(x):
        return sorted(x.flatten(1).sum(1).tolist())

    assert sums(torch.cat([fed.root.x, fed.ds.x_test])) == pytest.approx(sums(full.x_test))
    train_rows = {round(v, 4) for v in sums(full.x_train)}
    assert not any(round(v, 4) in train_rows for v in sums(fed.root.x))  # nothing drawn from the training pool
    # the client shards are untouched by the root: same split digest as without fltrust
    assert sync.Federation(load_config(None, BASE)).split.digest() == fed.split.digest()
    assert fed.run_round()["outcome"] == "commit"


def test_fltrust_root_size_must_fit_the_test_set(monkeypatch):
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    cfg = load_config(None, [*BASE, "aggregation.aggregator=fltrust", "aggregation.root_size=500"])
    with pytest.raises(ValueError, match="root_size"):
        sync.Federation(cfg)

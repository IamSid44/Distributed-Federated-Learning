from pathlib import Path

import pytest
import yaml

from dfl.config import DEFAULTS, load_config, validate

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = sorted((ROOT / "experiments").rglob("*.yaml"))


def _grid_overrides(grid: dict) -> list[list[str]]:
    """Every run of a grid file as dotted overrides, expanded exactly as dfl.grid does."""
    from dfl.grid import expand

    return [ov for _, ov in expand(grid)]


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_experiment_config_validates(path: Path):
    data = yaml.safe_load(path.read_text()) or {}
    if "axes" in data:
        base = path.parent / data["base"]
        for ov in _grid_overrides(data):
            load_config(base, ov)
    else:
        load_config(path)


def test_defaults_validate_and_extensions_off():
    cfg = load_config()
    assert cfg["secagg"]["plus"] == {"enabled": False, "degree": 0, "t_frac": 0.5}
    assert cfg["compress"]["kind"] == "none" and cfg["compress"]["error_feedback"] is True
    assert cfg["emulation"] == {"batched": False, "chunk": 256}
    assert cfg["gossip"]["topology"] == "ring" and cfg["gossip"]["swim"]["indirect_k"] == 3
    assert cfg["fedlora"]["method"] == "naive" and cfg["fedlora"]["rank"] == 16
    assert cfg["obs"] == {"push": None}
    assert cfg["chaos"] == {"failpoints": [], "scenario": None}
    assert DEFAULTS["chaos"]["scenario"] is None


def test_partial_override_keeps_sibling_defaults():
    cfg = load_config(None, ["gossip.swim.period_s=2.0", "chaos.failpoints=[{round: 1, point: after_open}]"])
    assert cfg["gossip"]["swim"]["ping_timeout_s"] == 0.3
    assert cfg["chaos"]["scenario"] is None


@pytest.mark.parametrize("overrides, match", [
    (["compress.kind=topk", "secagg.enabled=true"], "incompatible with secagg"),
    (["async.enabled=true", "aggregation.aggregator=median"], "incompatible with robust"),
    (["async.enabled=true", "aggregation.aggregator=krum"], "incompatible with robust"),
    (["secagg.plus.enabled=true"], "requires secagg.enabled"),
    (["secagg.plus.degree=3"], "even"),
    (["secagg.plus.t_frac=0"], "t_frac"),
    (["compress.kind=zip"], "compress.kind"),
    (["compress.k_frac=1.5"], "k_frac"),
    (["gossip.topology=star"], "gossip.topology"),
    (["gossip.mode=eventual"], "gossip.mode"),
    (["gossip.churn.leave_rate=2"], "leave_rate"),
    (["gossip.swim.ping_timeout_s=5"], "ping_timeout_s"),
    (["fedlora.method=lora"], "fedlora.method"),
    (["emulation.chunk=0"], "emulation.chunk"),
    (["obs.push=nowhere"], "obs.push"),
])
def test_validate_rejects(overrides, match):
    with pytest.raises(ValueError, match=match):
        load_config(None, overrides)


@pytest.mark.parametrize("overrides", [
    ["compress.kind=qsgd"],
    ["secagg.enabled=true", "secagg.plus.enabled=true", "secagg.plus.degree=4"],
    ["async.enabled=true", "aggregation.aggregator=fedprox"],
    ["aggregation.aggregator=median"],
    ["obs.push='10.0.0.1:9000'", "chaos.scenario=experiments/chaos/x.yaml"],
    ["gossip.topology=exponential", "gossip.mode=async"],
])
def test_validate_accepts(overrides):
    validate(load_config(None, overrides))

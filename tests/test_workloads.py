"""Deployed FedLoRA workload (dfl.workloads, dfl.fedlora.lora / textdomains / run_flat): config
keys under fedlora.deploy, client weights, the FedBuff staleness scale, the coordinator-side adapter
spec, the GPU-lock offloaded trainer and a 1-round flat run on a tiny random Qwen2."""

from __future__ import annotations

import functools
import importlib.util
import math

import pytest
import torch

from dfl.config import load_config
from dfl.emulation.fedbuff import staleness_discount
from dfl.fedlora import DEPLOY_DEFAULTS, deploy_cfg
from dfl.workloads import expected_weight, fedlora_settings, is_fedlora, staleness_scale

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
SMOKE = "experiments/e10/deploy_smoke.yaml"


def _tiny_cached() -> bool:
    if importlib.util.find_spec("transformers") is None:
        return False
    from huggingface_hub import try_to_load_from_cache

    return all(isinstance(try_to_load_from_cache(TINY, f), str)
               for f in ("config.json", "model.safetensors", "tokenizer.json"))


HAVE_TINY = _tiny_cached()
needs_tiny = pytest.mark.skipif(not HAVE_TINY, reason=f"needs transformers and {TINY} in the HF cache")


def smoke_cfg(tmp_path, *extra: str) -> dict:
    return load_config(SMOKE, [f"deploy.state_dir={(tmp_path / 'state').as_posix()}", *extra])


# ------------------------------------------------------------------ config
def test_deploy_keys_do_not_collide_with_the_dolly_sweep():
    cfg = load_config(None, ["fedlora.deploy.r=4", "fedlora.deploy.method=local", "fedlora.rank=32"])
    fl = deploy_cfg(cfg)
    assert fl["r"] == 4 and fl["method"] == "local" and cfg["fedlora"]["rank"] == 32
    assert fl["seq_len"] == DEPLOY_DEFAULTS["seq_len"]  # missing keys fall back to the defaults
    assert deploy_cfg({})["model"] == DEPLOY_DEFAULTS["model"]
    with pytest.raises(ValueError, match="fedlora.deploy.method"):
        deploy_cfg({"fedlora": {"deploy": {"method": "fedsgd"}}})


def test_e10_deploy_configs_load(tmp_path):
    cfg = smoke_cfg(tmp_path)
    assert is_fedlora(cfg) and not is_fedlora(load_config(None))
    fl = fedlora_settings(cfg)
    assert fl["model"] == TINY and fl["domains"] == ["synthetic:0", "synthetic:1"]
    dep = load_config("experiments/e10/deploy.yaml")
    assert fedlora_settings(dep)["method"] == "ffa" and len(fedlora_settings(dep)["domains"]) == 4
    with pytest.raises(ValueError, match="naive"):
        fedlora_settings(smoke_cfg(tmp_path, "fedlora.deploy.method=flora"))
    with pytest.raises(ValueError, match=r"clients\.n|per client"):  # load_config or fedlora_settings
        fedlora_settings(smoke_cfg(tmp_path, "clients.n=3", "round.min_participants=2"))


def test_expected_weight():
    cfg = load_config(None)
    assert expected_weight(cfg, 120, False) == 120.0
    assert expected_weight(cfg, 120, True) == 120.0 / float(cfg["secagg"]["weight_ref"])
    uni = load_config(None, ["aggregation.weighting=uniform"])
    assert expected_weight(uni, 120, False) == 1.0


def test_staleness_scale_is_the_fedbuff_discount():
    assert staleness_scale(0) == 1.0
    for tau in (1, 3, 10):
        assert staleness_scale(tau) == staleness_discount(tau, 0.5)
        assert math.isclose(staleness_scale(tau), 1 / math.sqrt(1 + tau), rel_tol=1e-12)
        assert staleness_scale(tau, 1.0) == staleness_discount(tau, 1.0)
        assert staleness_scale(tau, 0.0) == 1.0


def test_synthetic_domains_are_deterministic_and_distinct():
    from dfl.fedlora.textdomains import load_domain

    a = load_domain(TINY, "synthetic:0", 16, 8, 2)
    b = load_domain(TINY, "synthetic:0", 16, 8, 2)
    c = load_domain(TINY, "synthetic:1", 16, 8, 2)
    assert a["train"].shape == (8, 16) and a["test"].shape == (2, 16)
    assert torch.equal(a["train"], b["train"]) and not torch.equal(a["train"], c["train"])
    assert not torch.equal(a["train"][:2], a["test"])


# ------------------------------------------------------------------ coordinator and client sides
@needs_tiny
@pytest.mark.parametrize("method", ["ffa", "naive"])
def test_lora_spec_matches_the_client_trainer(tmp_path, method):
    """The coordinator builds the initial adapter from the model's config alone; it must equal the
    clients' LoRATrainer.init_model bit for bit (same layers, order and seeded A)."""
    from dfl.fedlora.lora import LoRATrainer
    from dfl.workloads import LoRASpec, server_workload

    cfg = smoke_cfg(tmp_path, f"fedlora.deploy.method={method}")
    fl = fedlora_settings(cfg)
    spec, x, y, digest = server_workload(cfg)
    assert isinstance(spec, LoRASpec) and x is None and y is None and len(digest) == 64
    v = spec.init_model(0)
    ref = LoRATrainer(fl, "cpu", int(cfg["seed"])).init_model(0)
    assert v.dtype == torch.float32 and torch.equal(v, ref)
    with pytest.raises(NotImplementedError):
        spec.train(v, None, None)


def test_offloaded_context_drops_callables_and_pickles():
    import pickle

    from dfl.interfaces import RoundContext
    from dfl.workloads import _picklable

    r, aborted = 3, set()
    ctx = RoundContext(r, 0, torch.zeros(4), {"seed": 0}, client_id="c000", n_samples=8)
    ctx.extra.update(should_stop=lambda: r in aborted, max_steps=5)  # the client's closure is local
    with pytest.raises((AttributeError, pickle.PicklingError)):
        pickle.dumps(ctx)
    out = pickle.loads(pickle.dumps(_picklable(ctx)))
    assert out.extra == {"max_steps": 5} and out.round_id == r and torch.equal(out.global_model, ctx.global_model)
    assert "should_stop" in ctx.extra  # the parent's context is left untouched


@needs_tiny
def test_offloaded_trainer_under_gpu_lock_matches_in_process(tmp_path):
    from dfl.common.gpulock import gpu_lock
    from dfl.fedlora.lora import LoRATrainer
    from dfl.interfaces import RoundContext
    from dfl.workloads import LoRASpec, _OffloadedLoRATrainer, client_workload

    cfg = smoke_cfg(tmp_path)
    trainer, shard, device = client_workload(cfg, 1, "cpu")
    assert isinstance(trainer, _OffloadedLoRATrainer) and device == "cpu"
    assert len(shard) == int(fedlora_settings(cfg)["n_train"])
    assert trainer.lock_path == tmp_path / "state" / "gpu.lock"
    with gpu_lock(trainer.lock_path):  # the lock is re-entrant across sequential holders
        pass
    fl = fedlora_settings(cfg)
    v0 = LoRASpec(fl, 0).init_model(0)
    ctx = RoundContext(0, 0, v0, cfg, client_id=shard.client_id, n_samples=len(shard))
    ctx.extra["should_stop"] = lambda: False  # as the deployed client sets it; must not reach the child
    trainer.device = "cpu"  # the child would pick CUDA when present; compare like with like
    delta, n, loss = trainer.train(v0, shard, ctx)  # a spawned child process, under the lock
    assert n == len(shard) and math.isfinite(loss) and trainer.lock_wait_s >= 0
    ref, _, _ = LoRATrainer(fl, "cpu", 0).train(v0, shard, ctx)
    assert torch.equal(delta, ref)


# ------------------------------------------------------------------ analysis: deployed vs emulated
def test_analysis_matches_deployed_runs_with_their_emulated_twin(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1] / "analysis"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("analysis_e10", root / "e10.py")
    e10 = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "analysis_e10", e10)
    spec.loader.exec_module(e10)
    monkeypatch.setattr(e10, "RUNS", tmp_path)

    def run(dirname: str, name: str, seed: int, meta: dict) -> None:
        d = tmp_path / dirname
        d.mkdir()
        (d / "config.yaml").write_text(yaml.safe_dump({"name": name, "seed": seed}))
        (d / "meta.json").write_text(json.dumps({"run_id": dirname, **meta}))

    run("t1_e10dep_aa", "e10dep", 0, {"adapter_sha256": "h0"})
    run("t1_e10dep_bb", "e10dep", 1, {"adapter_sha256": "h1"})
    run("t2_e10dep_deploy_cc", "e10dep_deploy", 0, {"final_model_sha256": "h0", "committed": 20})
    run("t2_e10dep_deploy_dd", "e10dep_deploy", 1, {"final_model_sha256": "zz", "committed": 20})
    run("t3_e10dep_smoke_deploy_ee", "e10dep_smoke_deploy", 0, {"final_model_sha256": "h0"})
    rows = {r["seed"]: r for r in e10.deployed("e10dep", evaluate=False)}
    assert set(rows) == {0, 1}
    assert rows[0]["identical_to_emulation"] and not rows[1]["identical_to_emulation"]


# ------------------------------------------------------------------ flat run (the emulated twin)
@needs_tiny
def test_flat_run_one_round_is_deterministic(tmp_path, monkeypatch):
    import json

    from dfl.common.hashing import tensor_hash
    from dfl.fedlora import run_flat
    from dfl.runs import Run

    monkeypatch.setattr(run_flat, "Run", functools.partial(Run, root=tmp_path / "runs"))
    argv = ["--config", SMOKE, "rounds=1", f"deploy.state_dir={(tmp_path / 'state').as_posix()}"]
    ids = [run_flat.main(argv) for _ in range(2)]
    metas = [json.loads((tmp_path / "runs" / i / "meta.json").read_text()) for i in ids]
    assert metas[0]["adapter_sha256"] == metas[1]["adapter_sha256"]
    adapter = torch.load(tmp_path / "runs" / ids[0] / "adapter.pt")
    assert tensor_hash(adapter) == metas[0]["adapter_sha256"]
    assert metas[0]["method"] == "ffa" and metas[0]["shared_params"] == adapter.numel()

"""What a deployed client trains on and what the coordinator evaluates with, per workload.

  vision   (default) image classification: SGDTrainer over the client's shard file
  fedlora  federated LoRA on a small LLM (E10): client i fine-tunes on text domain
           fedlora.deploy.domains[i]; the coordinator only needs adapter shapes, so it never loads
           the language model, and the final adapter is evaluated offline
           (python analysis/e10.py deployed) from the blob store

The FedLoRA settings are the `fedlora.deploy.*` keys (dfl.fedlora.DEPLOY_DEFAULTS); the `fedlora.*`
keys above them belong to the Dolly emulation sweep (dfl.fedlora.run).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import torch

from dfl.data.split import client_id
from dfl.fedlora import deploy_cfg
from dfl.interfaces import RoundContext, Shard, Trainer, Vector


def expected_weight(cfg: dict, n_samples: int, secagg: bool) -> float:
    """The aggregation weight a client reports and the coordinator checks (same expression on both
    sides, so the floats agree exactly)."""
    w = float(n_samples) if cfg["aggregation"]["weighting"] == "samples" else 1.0
    return w / float(cfg["secagg"]["weight_ref"]) if secagg else w


def staleness_scale(staleness: int, exponent: float = 0.5) -> float:
    """FedBuff's discount s(tau) = (1 + tau)^-exponent (cfg["async"]["staleness_exponent"]; 0.5 gives
    1 / sqrt(1 + tau)), the same function the emulator uses. It scales the update itself, not its
    weight: a weighted average would divide a weight discount back out whenever every buffered
    update is stale, and stale updates would then count in full."""
    from dfl.emulation.fedbuff import staleness_discount

    return staleness_discount(staleness, exponent)


def is_fedlora(cfg: dict) -> bool:
    return cfg.get("workload", "vision") == "fedlora"


DEPLOYABLE = ("naive", "ffa")  # flora / full / local exist only in dfl.fedlora.run_flat


def fedlora_settings(cfg: dict) -> dict:
    """The flat fedlora.deploy block for a deployed run, checked."""
    fl = deploy_cfg(cfg)
    if fl["method"] not in DEPLOYABLE:
        raise ValueError(f"deployed FedLoRA supports fedlora.deploy.method in {DEPLOYABLE}, got {fl['method']!r}")
    n = int(cfg["clients"]["n"])
    if n > len(fl["domains"]):
        raise ValueError(f"clients.n={n} but only {len(fl['domains'])} fedlora.deploy.domains (one per client)")
    return fl


def prepare_fedlora_data(cfg: dict) -> None:
    """Build the token-block cache for every client's domain (launcher side, before clients start)."""
    from dfl.fedlora.textdomains import load_domain

    fl = fedlora_settings(cfg)
    for d in fl["domains"][: int(cfg["clients"]["n"])]:
        load_domain(fl["model"], d, int(fl["seq_len"]), int(fl["n_train"]), int(fl["n_test"]))


class LoRASpec(Trainer):
    """Coordinator side of FedLoRA: the initial adapter, built from the model's config file alone.

    Must match LoRATrainer.init_model exactly (same layer names, order and A init).
    cfg is the flat fedlora.deploy block (dfl.fedlora.deploy_cfg)."""

    def __init__(self, cfg: dict, seed: int):
        from transformers import AutoConfig

        from dfl.fedlora.lora import TARGETS

        self.cfg = cfg
        self.seed = seed
        c = AutoConfig.from_pretrained(cfg["model"])
        h, nh, nkv = c.hidden_size, c.num_attention_heads, c.num_key_value_heads
        hd = getattr(c, "head_dim", None) or h // nh
        io = {"q_proj": (h, nh * hd), "k_proj": (h, nkv * hd), "v_proj": (h, nkv * hd), "o_proj": (nh * hd, h)}
        self.layers = sorted((f"model.layers.{i}.self_attn.{t}", *io[t])
                             for i in range(c.num_hidden_layers) for t in TARGETS)
        self.kind = "b" if cfg["method"] == "ffa" else "ab"

    def init_model(self, seed: int) -> Vector:
        from dfl.common.seeds import torch_gen

        r = int(self.cfg["r"])
        parts = []
        for name, fan_in, fan_out in self.layers:
            if self.kind == "ab":
                g = torch_gen(self.seed, "lora_A", name)
                bound = 1.0 / math.sqrt(fan_in)  # same arithmetic as LoRALinear.init_A, bit for bit
                parts.append(((torch.rand((r, fan_in), generator=g) * 2 - 1) * bound).reshape(-1))
            parts.append(torch.zeros(fan_out * r))
        return torch.cat(parts).float()

    def train(self, model_state: Vector, shard: Shard, ctx: RoundContext):
        raise NotImplementedError("the coordinator does not train")

    def evaluate(self, model_state: Vector, x=None, y=None) -> dict[str, float]:
        return {"loss": float("nan"), "accuracy": float("nan")}


def _picklable(ctx: RoundContext) -> RoundContext:
    """ctx without callables in `extra` (the client's should_stop closure): the child process cannot
    receive them, and cannot watch the parent's abort state anyway, so the round runs to completion."""
    return dataclasses.replace(ctx, extra={k: v for k, v in ctx.extra.items() if not callable(v)})


def _train_in_child(cfg: dict, seed: int, device: str, model_state, shard, ctx):
    """Runs in a fresh process: load the base model, train once, return the delta."""
    from dfl.common.seeds import set_global_determinism
    from dfl.fedlora.lora import LoRATrainer

    set_global_determinism(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    return LoRATrainer(cfg, device, seed).train(model_state, shard, ctx)


class _OffloadedLoRATrainer:
    """LoRATrainer that exists only while it trains. Under a cross-process GPU lock, each round
    runs in a short-lived child process that loads the base model, trains and exits, so an idle
    client holds no GPU memory at all (not even a CUDA context, about 0.75 GB each on Windows) and
    no copy of the LLM in RAM. Costs a process start and a model load per round; the base weights
    are read-only and A is re-derived from the seed, so it is the same computation."""

    def __init__(self, cfg: dict, seed: int, lock_path: Path):
        self.cfg = cfg
        self.seed = seed
        self.lock_path = lock_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lock_wait_s = 0.0

    def train(self, model_state, shard, ctx):
        import multiprocessing as mp
        import time
        from concurrent.futures import ProcessPoolExecutor

        from dfl.common.gpulock import gpu_lock

        t0 = time.monotonic()
        with gpu_lock(self.lock_path):
            self.lock_wait_s = time.monotonic() - t0
            with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
                return pool.submit(_train_in_child, self.cfg, self.seed, self.device, model_state.cpu(),
                                   shard, _picklable(ctx)).result()

    def init_model(self, seed):
        raise NotImplementedError("clients receive the model from the coordinator")

    def evaluate(self, model_state, x, y=None):
        raise NotImplementedError("adapters are evaluated offline")


def client_workload(cfg: dict, index: int, device: str):
    """(trainer, shard, device for received models) for client `index`."""
    if is_fedlora(cfg):
        from dfl.fedlora.textdomains import load_domain

        fl = fedlora_settings(cfg)
        torch.use_deterministic_algorithms(True, warn_only=True)  # some LM kernels have no deterministic variant
        domain = fl["domains"][index]
        d = load_domain(fl["model"], domain, int(fl["seq_len"]), int(fl["n_train"]), int(fl["n_test"]))
        shard = Shard(client_id(index), d["train"], torch.zeros(len(d["train"])))
        lock = Path(cfg["deploy"]["state_dir"]) / "gpu.lock"
        return _OffloadedLoRATrainer(fl, int(cfg["seed"]), lock), shard, "cpu"  # no CUDA outside the lock
    from dfl.data.shards import load_shard
    from dfl.plugins.trainers.sgd import SGDTrainer

    d = load_shard(cfg, index)  # this client's data only
    shard = Shard(client_id(index), d["x"].to(device), d["y"].to(device))
    return SGDTrainer(cfg["train"], int(d["x"].shape[1]), int(d["num_classes"]), device), shard, device


def server_workload(cfg: dict):
    """(trainer, x_test, y_test, split digest) for the coordinator."""
    if is_fedlora(cfg):
        fl = fedlora_settings(cfg)
        digest = hashlib.sha256(json.dumps({k: fl[k] for k in ("model", "domains", "seq_len", "n_train")},
                                           sort_keys=True).encode()).hexdigest()
        return LoRASpec(fl, int(cfg["seed"])), None, None, digest
    from dfl.data.datasets import load_dataset
    from dfl.data.split import split_for_run
    from dfl.plugins.trainers.sgd import SGDTrainer

    ds = load_dataset(cfg["dataset"]["name"])
    digest = split_for_run(cfg, ds.y_train.numpy()).digest()
    trainer = SGDTrainer(cfg["train"], ds.input_shape[0], ds.num_classes, cfg["deploy"]["coordinator_device"])
    return trainer, ds.x_test, ds.y_test, digest

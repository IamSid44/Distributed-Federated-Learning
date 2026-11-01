"""Run configuration: YAML file + dotted CLI overrides, merged over DEFAULTS, validated, hashed.

The fully resolved config is what gets hashed and logged, so a run is identified
by everything that influenced it, defaults included.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from dfl.common.hashing import json_hash

DEFAULTS: dict[str, Any] = {
    "name": "run",
    "workload": "vision",          # vision | fedlora (E10, see dfl.workloads)
    "seed": 0,
    "device": "cuda",
    "rounds": 50,
    "dataset": {"name": "mnist"},
    "clients": {"n": 5},
    "split": {"kind": "iid"},
    "train": {
        "model": "mnist_cnn",
        "local_epochs": 2,
        "batch_size": 32,
        "lr": 0.05,
        "momentum": 0.0,
        "weight_decay": 0.0,
        "prox_mu": 0.0,
        "max_local_steps": None,
        "eval_batch_size": 2048,
    },
    "round": {
        "selector": "random",
        "cohort_size": None,       # None: every alive client (spec runs, N = 5)
        "over_selection": 1.0,     # cohort = ceil(over_selection * K) when cohort_size is None and > 1
        "min_participants": 3,     # K
        "deadline": {
            "policy": "fixed",     # fixed | adaptive
            "fixed_s": 30.0,
            "min_s": 30.0,         # adaptive: max(min_s, mult * median of last `window` rounds), capped
            "mult": 3.0,
            "window": 5,
            "cap_s": 120.0,
            "extension_frac": 0.5, # one extension of T * frac when fewer than K by T
        },
    },
    "aggregation": {
        "aggregator": "fedavg",
        "weighting": "samples",    # samples | uniform
        "server_lr": 1.0,
        "fixed_point_bits": 24,
        "params": {},              # robust aggregators: beta, f, multi, bound
        # Emulation: aggregate over random groups of this size, each reduced to its weighted
        # sum first, exactly what grouped SecAgg hands the server (E6). 0: no grouping.
        "group_size": 0,
        "root_size": 100,          # FLTrust: clean server-side samples
    },
    # Emulation-only fault and timing model. Deployment mode injects real faults via chaos/.
    "sim": {
        "samples_per_s": 4000.0,   # nominal client training throughput
        "latency_s": 0.05,
        "bandwidth_Bps": 12.5e6,   # 100 Mbit/s
        "slowdown": {},            # {client_index: factor}, e.g. {4: 5.0}
        "dropout_prob": 0.0,       # per client per round
        "crash": {},               # {client_index: round from which it is dead}
        "join": {},                # {client_index: first round it may be selected}
        "exclude": [],             # client indices never selected (retraining without them)
        "sa_drop_after_share": {}, # deployment, SecAgg: {client_index: round}; dies after sending shares
    },
    # Uplink compression (WS7, plain mode): see dfl.plugins.compression.
    "comm": {"bytes_per_param": 4,
             "compression": {"kind": "none", "frac": 0.01, "levels": 16, "error_feedback": True}},
    "eval": {"every": 1},
    # Deployment mode: real processes over gRPC.
    "deploy": {
        "coordinator": "127.0.0.1:7000",   # single-node mode (replicas empty)
        "replicas": [],                    # Raft mode: [{id, client: host:port, raft: host:port}, ...]
        "blobs": ["127.0.0.1:7100", "127.0.0.1:7101"],
        "state_dir": "state",          # coordinator log and client state, under the run dir
        "client_device": "auto",       # cuda when available (5 clients ~ 2.5 GB), else cpu
        "abandon_stale": False,        # False: a late client still submits and is REJECTED_LATE
        "coordinator_device": "cpu",
        "heartbeat_s": 2.0,
        "dead_after_s": 6.0,           # missed heartbeats before the Selector skips a client
        "rpc_timeout_s": 5.0,
        "rpc_retries": 3,
        "start_timeout_s": 120.0,      # wait this long for N clients to join
        "early_close": True,           # close collection once every cohort member is accepted
        # Raft timing for real processes. The paper's 150-300 ms assumes a leader that never
        # stalls; a Python coordinator can block for longer while aggregating, so deployment
        # uses longer timeouts (the simulator keeps the paper's values).
        "raft": {"election_timeout_ms": [1000, 2000], "heartbeat_ms": 100, "rpc_timeout_s": 0.5},
    },
    # Secure aggregation (Bonawitz et al. 2017), deployment mode.
    "secagg": {
        "enabled": False,
        "group_size": 0,             # 0: the whole cohort is one group; g > 0: random groups of ~g
        "threshold_frac": 0.667,     # t = ceil(frac * group size), at least 2
        "scale_bits": 16,            # fixed-point scale 2^s; sums of a group cannot wrap mod 2^32
        "weight_ref": 65536,         # client sends w = n_k / weight_ref (<= 1) and w * delta
        "keys_timeout_s": 10.0,      # per key round (advertise, share)
        "unmask_timeout_s": 10.0,
    },
    # Asynchronous FedBuff (WS5, emulation, plain mode only); `rounds` then counts server steps.
    # In deployment every live client trains back to back and a round closes once `buffer` updates
    # are in (or after max_wait_s); weights are n_k / sqrt(1 + staleness).
    "async": {"enabled": False, "concurrency": 10, "buffer": 10, "max_wait_s": 120.0},
    # Differential privacy (WS4, emulation): see dfl.plugins.transforms for the modes.
    "dp": {
        "mode": "off",               # off | clip | central | distributed
        "clip": 1.0,                 # C, client-level L2 bound on the update
        "sigma": 0.0,                # noise multiplier
        "delta": 1e-5,
        "weight_cap": None,          # n_cap: weight = min(n_k / n_cap, 1); None: weight 1
        "scale_bits": None,          # distributed: None derives s from the wraparound bound
        "mia": False,                # loss-threshold membership inference on the final model
    },
    # Byzantine clients (WS3, emulation). fraction of N is malicious, chosen once per run.
    # clients: explicit malicious client indices (deployment demos); None: a seeded random `fraction` of N.
    "attack": {"name": "none", "fraction": 0.0, "params": {}, "start_round": 0, "clients": None},
    # Start from a checkpoint instead of a fresh init: a flat-vector .safetensors (or a .pt tensor).
    "init": {"model_path": None},
    # Deterministic fault injection. failpoints: [{round: 3, point: after_aggregated}, ...]
    "chaos": {"failpoints": []},
}


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_override(s: str) -> dict[str, Any]:
    """'train.lr=0.1' -> {'train': {'lr': 0.1}}; the value is parsed as YAML."""
    key, _, raw = s.partition("=")
    if not _:
        raise ValueError(f"override must look like a.b=value, got {s!r}")
    value = yaml.safe_load(raw)
    node: dict[str, Any] = {}
    cur = node
    parts = key.split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value
    return node


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Read a YAML config, resolving an optional `base:` key (path relative to this file)."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config base cycle through {path}")
    data = yaml.safe_load(path.read_text()) or {}
    base = data.pop("base", None)
    if base is None:
        return data
    return deep_merge(_read_yaml(path.parent / base, (*seen, path)), data)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        cfg = deep_merge(cfg, _read_yaml(Path(path)))
    for o in overrides or []:
        cfg = deep_merge(cfg, parse_override(o))
    validate(cfg)
    return cfg


def validate(cfg: dict[str, Any]) -> None:
    n = int(cfg["clients"]["n"])
    k = int(cfg["round"]["min_participants"])
    if n < 1:
        raise ValueError("clients.n must be >= 1")
    if not 1 <= k <= n:
        raise ValueError(f"round.min_participants K={k} must be in [1, N={n}]")
    if cfg["aggregation"]["weighting"] not in ("samples", "uniform"):
        raise ValueError("aggregation.weighting must be samples or uniform")
    if cfg["round"]["deadline"]["policy"] not in ("fixed", "adaptive"):
        raise ValueError("round.deadline.policy must be fixed or adaptive")
    if int(cfg["train"]["local_epochs"]) < 1:
        raise ValueError("train.local_epochs must be >= 1")
    check_compatibility(cfg)


def check_compatibility(cfg: dict[str, Any]) -> None:
    """The mode x transform matrix (workflow section 16), enforced when a config is loaded."""
    secagg = bool(cfg["secagg"]["enabled"])
    asyn = bool(cfg["async"]["enabled"])
    comp = cfg["comm"]["compression"]["kind"]
    dp = cfg["dp"]["mode"]
    if secagg and asyn:
        raise ValueError("SecAgg needs a synchronous cohort: secagg and async do not compose")
    if secagg and comp in ("topk", "qsgd"):
        raise ValueError(f"{comp} compression is plain mode only: masked sums need dense fixed-point vectors")
    if asyn and dp == "distributed":
        raise ValueError("async FedBuff supports central DP only (no fixed cohort to size the noise for)")
    if comp != "none" and dp == "distributed":
        raise ValueError("compression after distributed DP noise is not supported; use central DP")


def config_hash(cfg: dict[str, Any]) -> str:
    return json_hash(cfg)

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
    "workload": "vision",            # vision | fedlora (deployed FedLoRA, E10: see dfl.workloads)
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
    "comm": {"bytes_per_param": 4},
    "eval": {"every": 1},
    # Deployment mode: real processes over gRPC.
    "deploy": {
        "coordinator": "127.0.0.1:7000",   # single-node mode (replicas empty)
        "replicas": [],                    # Raft mode: [{id, client: host:port, raft: host:port}, ...]
        "blobs": ["127.0.0.1:7100", "127.0.0.1:7101"],
        "state_dir": "state",          # coordinator log and client state, under the run dir
        # F7: cpu. Many client processes share one GPU (4 GB laptop: cuDNN/OOM failures) and the spec
        # classifier trains fine on CPU. "auto" picks cuda when available; E0 needs the same device as
        # the emulation run, so experiments/e0 pins device: cpu.
        "client_device": "cpu",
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
        # SecAgg+ (Bell et al. 2020): each member masks with and shares keys to its neighbours in a
        # seeded Harary graph of degree k instead of the whole group.
        "plus": {
            "enabled": False,
            "degree": 0,             # k; 0: 2*ceil(log2 n), made even and capped at n - 1
            "t_frac": 0.5,           # t = max(2, ceil(t_frac * k) + 1), capped at k + 1
        },
    },
    # Update compression (WP12), FL uplink and gossip exchange. Incompatible with SecAgg.
    "compress": {
        "kind": "none",              # none | topk | randk | qsgd | sign | q8 (8-bit uniform quantization)
        "k_frac": 0.01,              # topk / randk: fraction of coordinates kept
        "bits": 4,                   # qsgd: quantization bits
        "error_feedback": True,      # keep the compression residual and add it to the next update
        # rand-k / QSGD form: True unbiased (rand-k scaled by d/k), False contraction (error feedback,
        # CHOCO gossip). None: unbiased without error feedback, contraction with it.
        "rescale": None,
    },
    # Emulation engine: batched trains a chunk of clients at once with torch.func.vmap.
    "emulation": {"batched": False, "chunk": 256},
    # Decentralized learning (E14): D-PSGD over a fixed topology with SWIM membership.
    "gossip": {
        "topology": "ring",          # ring | torus | regular | exponential | complete
        "degree": 4,                 # regular: random d-regular graph
        "mode": "sync",              # sync | async
        "steps": 200,                # gossip steps (sync) or per-node exchanges (async)
        "local_steps": 1,            # SGD steps between exchanges
        "churn": {"leave_rate": 0.0, "join_rate": 0.0,   # per node per step
                  "min_alive": 2, "events": []},         # events: scheduled [{step, leave|join: [...]}]
        # Read by dfl.gossip.dpsgd (its EXTRA_DEFAULTS mirror these; here so they are hashed and validated).
        "rewire": True,              # rebuild the topology over the survivors after churn
        "detect_steps": 0,           # steps before membership notices a departure
        "eval_nodes": 8,             # nodes whose own model is evaluated each eval step
        "compress_gamma": 1.0,       # CHOCO consensus step size when a compressor is set
        "stale_mix": False,          # sync: undetected departed nodes keep their frozen last model in the mix
        "swim": {"period_s": 1.0, "ping_timeout_s": 0.3, "indirect_k": 3, "suspect_s": 3.0},
    },
    # Federated LoRA fine-tuning (E10): one Dolly-15k category per domain.
    "fedlora": {
        "model": "Qwen/Qwen2.5-0.5B",
        "rank": 16,
        "alpha": 32,
        "method": "naive",           # naive (average A and B) | ffa (freeze A) | flora (stack) | full
        "max_len": 512,
        "domains": ["open_qa", "general_qa", "classification", "closed_qa", "brainstorming",
                    "information_extraction", "summarization", "creative_writing"],
        # Deployed FedLoRA (workload: fedlora): client i fine-tunes on text domain i through the real
        # Raft control plane and blob store (dfl.workloads, dfl.fedlora.lora / textdomains).
        "deploy": {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "domains": ["math", "code", "medical", "encyclopedia", "dialogue", "news"],
            "seq_len": 256,
            "n_train": 640,
            "n_test": 64,
            "method": "ffa",         # naive | ffa (deployable); flora | full | local (run_flat only)
            "r": 8,
            "alpha": 16,             # scale alpha / r = 2
            "lr": 5.0e-4,            # AdamW on the adapter
            "full_lr": 1.0e-3,       # plain SGD for the full fine-tune
            "local_steps": 10,
            "batch_size": 4,
            "eval_every": 5,         # run_flat: rounds between held-out evaluations
            "demo_tokens": 60,       # run_flat: greedy tokens per before/after completion (0: none)
        },
    },
    # Observability: push events to a collector at host:port (env DFL_OBS_ADDR wins). None: local only.
    "obs": {"push": None},
    # Asynchronous FedBuff (WS5, plain mode only); `rounds` then counts server steps.
    # Staleness discount s(tau) = (1 + tau)^-staleness_exponent scales an update before the configured
    # aggregator (fedavg) averages the buffer with the usual sample weights; 0 disables the discount.
    # Deployment: every live client trains back to back; a round closes once `buffer` updates are in
    # (or after max_wait_s), and the leader applies s(tau) from each update's logged base round.
    "async": {"enabled": False, "concurrency": 10, "buffer": 10, "staleness_exponent": 0.5,
              "max_wait_s": 120.0},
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
    # Byzantine clients (WS3). fraction of N is malicious, chosen once per run (seeded, the same set in
    # emulation and deployment: dfl.plugins.attacks.malicious_indices); clients: explicit indices instead.
    "attack": {"name": "none", "fraction": 0.0, "params": {}, "start_round": 0, "clients": None},
    # Start from a checkpoint instead of a fresh init: a flat-vector .safetensors (or a .pt tensor).
    "init": {"model_path": None},
    # Deterministic fault injection. failpoints: [{round: 3, point: after_aggregated}, ...]
    # scenario: path to a chaos timeline YAML (deployment, dfl.chaos), None: no scenario.
    "chaos": {"failpoints": [], "scenario": None},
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
    _validate_extensions(cfg)
    from dfl.plugins.modes import check_config  # lazy: pulls in the aggregator plugins (torch)

    check_config(cfg)


COMPRESS_KINDS = ("none", "topk", "randk", "qsgd", "sign", "q8")
GOSSIP_TOPOLOGIES = ("ring", "torus", "regular", "exponential", "complete")
FEDLORA_METHODS = ("naive", "ffa", "flora", "full")
WORKLOADS = ("vision", "fedlora")
PLAIN_AGGREGATORS = ("fedavg", "fedprox")  # FedBuff applies a plain buffered mean, nothing else


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _validate_extensions(cfg: dict[str, Any]) -> None:
    sa = cfg["secagg"]
    plus = sa["plus"]
    if plus["enabled"]:
        _check(bool(sa["enabled"]), "secagg.plus.enabled requires secagg.enabled")
    deg = int(plus["degree"])
    _check(deg >= 0 and deg % 2 == 0, "secagg.plus.degree must be 0 (auto) or a positive even number")
    _check(0 < float(plus["t_frac"]) <= 1, "secagg.plus.t_frac must be in (0, 1]")

    c = cfg["compress"]
    _check(c["kind"] in COMPRESS_KINDS, f"compress.kind must be one of {COMPRESS_KINDS}")
    _check(0 < float(c["k_frac"]) <= 1, "compress.k_frac must be in (0, 1]")
    _check(1 <= int(c["bits"]) <= 16, "compress.bits must be in [1, 16]")
    _check(c["rescale"] is None or isinstance(c["rescale"], bool), "compress.rescale must be true, false or null")
    if c["kind"] != "none":
        _check(not sa["enabled"], "compress is incompatible with secagg (masked sums need dense updates)")

    _check(cfg["workload"] in WORKLOADS, f"workload must be one of {WORKLOADS}")
    init = cfg["init"]["model_path"]
    _check(init is None or isinstance(init, str), "init.model_path must be null or a path")

    if cfg["async"]["enabled"]:
        a = cfg["async"]
        _check(int(a["concurrency"]) >= 1 and int(a["buffer"]) >= 1, "async.concurrency and async.buffer must be >= 1")
        _check(float(a["staleness_exponent"]) >= 0, "async.staleness_exponent must be >= 0")
        _check(float(a["max_wait_s"]) > 0, "async.max_wait_s must be > 0")
        _check(int(a["buffer"]) >= int(cfg["round"]["min_participants"]),
               "async.buffer must be >= round.min_participants (a full buffer closes the round)")
        agg = cfg["aggregation"]["aggregator"]
        _check(agg in PLAIN_AGGREGATORS, f"async (FedBuff) is incompatible with robust aggregator {agg!r}")

    _check(int(cfg["emulation"]["chunk"]) >= 1, "emulation.chunk must be >= 1")

    g = cfg["gossip"]
    _check(g["topology"] in GOSSIP_TOPOLOGIES, f"gossip.topology must be one of {GOSSIP_TOPOLOGIES}")
    _check(g["mode"] in ("sync", "async"), "gossip.mode must be sync or async")
    _check(int(g["degree"]) >= 1, "gossip.degree must be >= 1")
    _check(int(g["detect_steps"]) >= 0 and int(g["eval_nodes"]) >= 1,
           "gossip.detect_steps must be >= 0 and gossip.eval_nodes >= 1")
    _check(float(g["compress_gamma"]) > 0, "gossip.compress_gamma must be > 0")
    _check(int(g["steps"]) >= 1 and int(g["local_steps"]) >= 1, "gossip.steps and gossip.local_steps must be >= 1")
    for k in ("leave_rate", "join_rate"):
        _check(0 <= float(g["churn"][k]) <= 1, f"gossip.churn.{k} must be in [0, 1]")
    sw = g["swim"]
    _check(0 < float(sw["ping_timeout_s"]) < float(sw["period_s"]), "gossip.swim: need 0 < ping_timeout_s < period_s")
    _check(int(sw["indirect_k"]) >= 0 and float(sw["suspect_s"]) > 0, "gossip.swim: indirect_k >= 0, suspect_s > 0")

    f = cfg["fedlora"]
    _check(f["method"] in FEDLORA_METHODS, f"fedlora.method must be one of {FEDLORA_METHODS}")
    _check(int(f["rank"]) >= 1 and int(f["max_len"]) >= 1, "fedlora.rank and fedlora.max_len must be >= 1")
    fd = f["deploy"]
    from dfl.fedlora import DEPLOY_METHODS  # pure Python: no llm extra needed

    _check(fd["method"] in DEPLOY_METHODS, f"fedlora.deploy.method must be one of {DEPLOY_METHODS}")
    _check(all(int(fd[k]) >= 1 for k in ("r", "seq_len", "n_train", "local_steps", "batch_size")),
           "fedlora.deploy: r, seq_len, n_train, local_steps and batch_size must be >= 1")
    if cfg["workload"] == "fedlora":
        from dfl.workloads import DEPLOYABLE

        _check(fd["method"] in DEPLOYABLE, f"workload fedlora: fedlora.deploy.method must be one of {DEPLOYABLE}")
        _check(len(fd["domains"]) >= int(cfg["clients"]["n"]),
               "workload fedlora: fedlora.deploy.domains needs one text domain per client")

    ac = cfg["attack"]
    _check(ac["clients"] is None or (isinstance(ac["clients"], list)
                                     and all(0 <= int(i) < int(cfg["clients"]["n"]) for i in ac["clients"])),
           "attack.clients must be null or a list of client indices in [0, N)")

    push = cfg["obs"]["push"]
    _check(push is None or (isinstance(push, str) and push.rpartition(":")[2].isdigit()),
           "obs.push must be null or host:port")
    scen = cfg["chaos"].get("scenario")
    _check(scen is None or isinstance(scen, str), "chaos.scenario must be null or a path")


def config_hash(cfg: dict[str, Any]) -> str:
    return json_hash(cfg)

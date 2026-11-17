"""Federated LoRA fine-tuning of causal LMs (E10). Two independent paths share this package:

1. Emulation sweep (the E10 study): Dolly-15k, one category per domain, PEFT adapters.
     dfl.fedlora.run        round loop (naive | ffa | flora [+ heterogeneous ranks] | full | centralized)
     dfl.fedlora.data       Dolly-15k records, tokenisation, client splits (iid | dirichlet | one_category)
     dfl.fedlora.model      transformers + PEFT model, adapter get/set per rank
     dfl.fedlora.aggregate  pure-torch aggregation rules (exactness tests in tests/test_fedlora_agg.py)
     dfl.fedlora.client     local training, perplexity, ROUGE-L
   Config: the `fedlora.*` keys (model, method, rank, alpha, max_len, domains, ...).

2. Deployed FedLoRA: the same Raft control plane and blob store as the vision runs federate a flat
   LoRA adapter vector (`workload: fedlora`, dfl.workloads); six streamed text domains, one per client.
     dfl.fedlora.lora         own LoRALinear on q/k/v/o, flat [A, B] or [B] vectors, LoRATrainer plugin
     dfl.fedlora.textdomains  text domains packed into token blocks (plus offline `synthetic:<k>` domains)
     dfl.fedlora.run_flat     the same computation in one process: the emulated twin of a deployed run
                              (bit-identical final adapter), and the naive/ffa/flora/full/local grid
   Config: the `fedlora.deploy.*` keys below; read them with `deploy_cfg(cfg)`.

`aggregate` and this module are pure Python/torch; the rest needs the `llm` extra.
"""

from __future__ import annotations

from typing import Any

# Defaults of `fedlora.deploy.*` (deployed FedLoRA and dfl.fedlora.run_flat).
DEPLOY_DEFAULTS: dict[str, Any] = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "domains": ["math", "code", "medical", "encyclopedia", "dialogue", "news"],  # client i trains domains[i]
    "seq_len": 256,          # tokens per packed block
    "n_train": 640,          # training blocks per domain
    "n_test": 64,            # held-out blocks per domain
    "method": "ffa",         # naive | ffa (deployable) ; flora | full | local (run_flat only)
    "r": 8,
    "alpha": 16,             # scale alpha / r
    "lr": 5.0e-4,            # AdamW on the adapter
    "full_lr": 1.0e-3,       # plain SGD for the full fine-tune (run_flat, method=full)
    "local_steps": 10,
    "batch_size": 4,
    "eval_every": 5,         # run_flat: rounds between held-out evaluations
    "demo_tokens": 60,       # run_flat: greedy tokens per before/after completion (0: none)
}
DEPLOY_METHODS = ("naive", "ffa", "flora", "full", "local")


def deploy_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """The flat `fedlora.deploy` block with defaults filled in (what LoRATrainer / LoRASpec read)."""
    over = ((cfg.get("fedlora") or {}).get("deploy")) or {}
    out = {**DEPLOY_DEFAULTS, **{k: v for k, v in over.items() if v is not None}}
    if out["method"] not in DEPLOY_METHODS:
        raise ValueError(f"fedlora.deploy.method must be one of {DEPLOY_METHODS}")
    out["domains"] = list(out["domains"])
    return out

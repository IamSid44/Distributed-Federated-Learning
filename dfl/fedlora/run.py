"""E10: federated LoRA fine-tuning of a causal LM, in-process emulation.

    python -m dfl.fedlora.run --config experiments/e10/smoke.yaml [key=value ...]
    python -m dfl.fedlora.run --grid experiments/e10/sweep_0.5b.yaml [--index i] [--list] [--dry-run]
    python -m dfl.fedlora.run --prefetch [--config X | --grid G]    # login node: fill the HF cache

The round loop reuses the emulator's pieces: RandomSelector, cohort_size and DeadlinePolicy
(with a timing model of local steps plus bytes over `sim.bandwidth_Bps`), Run (runs/<id>/ with
config, metrics.jsonl/parquet, meta) and derived seeds. Methods (fedlora.method, or centralized):
  naive    average A and B; logs agg_error = ||sum w BA - (sum w B)(sum w A)||_F / ||sum w BA||_F
  ffa      FFA-LoRA: A frozen at a seeded Gaussian init, B trained and averaged (exact)
  flora    FLoRA: stacked exact aggregate merged into the base; fresh adapter every round
           (A seeded by round, B = 0); fedlora.flora_ranks gives heterogeneous client ranks
  full     full fine-tuning FedAvg, streaming fp32 mean, fresh AdamW every round
  fedlora.centralized=true: one LoRA on the union of the client data, local_steps * cohort steps
           per round, persistent optimizer (the centralized reference; method stays naive)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng, set_global_determinism, torch_gen
from dfl.config import deep_merge, load_config
from dfl.core.round_policy import DeadlinePolicy, Outcome, RoundDecision, cohort_size
from dfl.data.split import client_id
from dfl.fedlora import aggregate as agg
from dfl.fedlora.client import batch_order, evaluate, local_train, rouge_l
from dfl.fedlora.data import CATEGORIES, holdout, load_records, make_client_split, tokenize
from dfl.fedlora.model import TARGETS, LoraModel, enable_checkpointing, load_model, load_tokenizer
from dfl.interfaces import ClientInfo
from dfl.plugins.selectors import SELECTORS
from dfl.runs import Run

METHODS = ("naive", "ffa", "flora", "full")

FEDLORA_DEFAULTS: dict[str, Any] = {
    "model": "Qwen/Qwen2.5-0.5B",
    "method": "naive",
    "centralized": False,         # True: the centralized LoRA reference instead of a federation
    "rank": 16,
    "alpha": 32,
    "targets": TARGETS,
    "flora_ranks": None,          # e.g. [4, 8, 16]: client i trains rank flora_ranks[i % len] (flora only)
    "max_len": 512,
    "domains": None,              # None: all 8 Dolly categories; else a list of category names
    "data": "dolly",              # dolly | synthetic
    "n_synthetic": 400,
    "max_train": None,            # cap on training examples (smoke runs)
    "eval_per_category": 100,     # held out per category
    "local_steps": 20,
    "batch_size": 8,
    "micro_batch": None,          # gradient accumulation chunk; None: whole batch at once
    "lr": 2.0e-4,
    "weight_decay": 0.0,
    "grad_clip": 1.0,
    "gradient_checkpointing": None,  # None: on for full fine-tuning only
    "eval_every": 5,              # committed rounds between held-out evaluations (and the last round)
    # "val_per_category": n > 0 carves a validation split out of the training data (not in the defaults,
    # so older configs keep their hash); every evaluation then also scores it, and the run records the
    # test perplexity at the round with the best validation perplexity (early stopping, meta best_*)
    "eval_batch_size": 8,
    "rouge_n": 50,                # greedy generations scored at the end (needs rouge_score); 0: off
    "rouge_max_new_tokens": 128,
    "bytes_per_param": 2,         # on the wire (bf16)
    "step_time_s": 0.25,          # timing model: simulated seconds per local step
}


def resolve(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fill fedlora defaults into cfg (so they are hashed with the run) and check them."""
    cfg = dict(cfg)
    fl = deep_merge(FEDLORA_DEFAULTS, {k: v for k, v in (cfg.get("fedlora") or {}).items() if v is not None})
    cfg["fedlora"] = fl
    if fl["method"] not in METHODS:
        raise ValueError(f"fedlora.method must be one of {METHODS}")
    if fl["centralized"] and fl["method"] != "naive":
        raise ValueError("fedlora.centralized trains one plain LoRA: leave fedlora.method=naive")
    if fl["flora_ranks"] and fl["method"] != "flora":
        raise ValueError("fedlora.flora_ranks needs fedlora.method=flora (naive/ffa need equal ranks)")
    return cfg


def decide(policy: DeadlinePolicy, arrivals: dict[str, float], k: int) -> RoundDecision:
    """DeadlinePolicy.decide when present; otherwise the same rule from its public deadline():
    commit with >= K arrivals by T, else extend once by T * extension_frac, else abort."""
    if hasattr(policy, "decide"):
        return policy.decide(arrivals, k)
    t = policy.deadline()
    on_time = sorted(c for c, a in arrivals.items() if a <= t)
    extended = len(on_time) < k
    if extended:
        t *= 1.0 + float(policy.cfg["extension_frac"])
        on_time = sorted(c for c, a in arrivals.items() if a <= t)
    late = sorted(c for c, a in arrivals.items() if a > t and math.isfinite(a))
    return RoundDecision(Outcome.COMMIT if len(on_time) >= k else Outcome.ABORT, t, extended, on_time, late)


class FedLoRA:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        fl = self.fl = cfg["fedlora"]
        self.seed = int(cfg["seed"])
        set_global_determinism(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)  # some HF CUDA kernels have no deterministic twin
        warnings.filterwarnings("once", message=".*deterministic.*")
        self.device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
        self.method = "central" if fl["centralized"] else fl["method"]
        self.amp = self.device.type == "cuda"

        self.tok = load_tokenizer(fl["model"])
        self.pad_id = int(self.tok.pad_token_id)
        records = load_records(fl["data"], self.seed, int(fl["n_synthetic"]))
        if isinstance(fl["domains"], list):
            records = [r for r in records if r["category"] in set(fl["domains"])]
        data = tokenize(records, self.tok, int(fl["max_len"]))
        mt = fl["max_train"]
        self.train_data, self.eval_data = holdout(data, int(fl["eval_per_category"]), self.seed,
                                                  None if mt is None else int(mt))
        self.val_data = None
        if int(fl.get("val_per_category") or 0) > 0:
            self.train_data, self.val_data = holdout(self.train_data, int(fl["val_per_category"]), self.seed,
                                                     key="fedlora_val")
        self.best: dict[str, Any] | None = None  # the evaluation with the lowest validation perplexity
        n = int(cfg["clients"]["n"])
        self.split = make_client_split(cfg["split"], self.train_data.cat, n, self.seed)
        self.shards = [self.train_data.subset(ix) for ix in self.split.indices]
        self.ids = [client_id(i) for i in range(n)]
        self.by_id = dict(zip(self.ids, range(n), strict=True))

        writes_base = self.method in ("flora", "full") or self.device.type == "cpu"
        dtype = torch.float32 if writes_base else torch.bfloat16
        base = load_model(fl["model"], dtype, self.device, self.seed, vocab_size=len(self.tok))
        gc = fl["gradient_checkpointing"]
        gc = self.method == "full" if gc is None else bool(gc)
        rank = int(fl["rank"])
        if self.method == "full":
            if gc:
                enable_checkpointing(base)
            self.model = base
            self.global_state = {k: p.detach().clone() for k, p in base.named_parameters()}
            self.n_full = sum(p.numel() for p in self.global_state.values())
            self.shapes: dict[str, tuple[int, int]] = {}
            self.ranks = [0] * n
        else:
            ranks = fl["flora_ranks"] or [rank]
            self.ranks = [int(ranks[i % len(ranks)]) for i in range(n)]
            alpha = {r: float(fl["alpha"]) * r / rank for r in set(self.ranks)}  # same scale alpha/rank for all
            self.lora = LoraModel(base, sorted(set(self.ranks)), alpha, list(fl["targets"]), gc)
            self.model = self.lora.model
            self.shapes = self.lora.shapes()
            self.n_full = self.lora.base_param_count()
            self.global_adapter = {k: v.to(self.device) for k, v in self.lora.fresh(rank, self.seed, "init").items()}
            self.n_adapter = sum(v.numel() for v in self.global_adapter.values())

        self.selector = SELECTORS[cfg["round"]["selector"]]()
        self.policy = DeadlinePolicy(cfg["round"]["deadline"])
        self.central_opt: torch.optim.Optimizer | None = None
        self.round_id = 0
        self.committed = 0
        self.sim_clock = 0.0
        self.cum_bytes = 0.0

    # ------------------------------------------------------------------ helpers
    def _bytes(self, ranks: list[int]) -> dict[str, float]:
        return agg.round_bytes(self.method, self.shapes, ranks, self.n_full, len(self.ids),
                               float(self.fl["bytes_per_param"]))

    def _train_cfg(self) -> dict[str, Any]:
        fl = self.fl
        return {"lr": fl["lr"], "weight_decay": fl["weight_decay"], "grad_clip": fl["grad_clip"],
                "micro_batch": fl["micro_batch"]}

    def _batches(self, n_examples: int, steps: int, *keys: object) -> list[torch.Tensor]:
        return batch_order(n_examples, int(self.fl["batch_size"]), steps, torch_gen(self.seed, "batches", *keys))

    def _train_client(self, i: int, r: int) -> tuple[dict[str, torch.Tensor], float]:
        """Run client i's local steps from the current global state; return its upload and mean loss."""
        shard, rank = self.shards[i], self.ranks[i]
        batches = self._batches(len(shard), int(self.fl["local_steps"]), self.ids[i], r)
        if self.method == "full":
            with torch.no_grad():
                for k, p in self.model.named_parameters():
                    p.copy_(self.global_state[k])
                    p.requires_grad_(True)
            params = list(self.model.parameters())
            loss = local_train(self.model, params, shard, batches, self._train_cfg(), self.pad_id, self.device,
                               self.amp)
            return {k: p.detach() for k, p in self.model.named_parameters()}, loss
        if self.method == "flora":
            start = self.lora.fresh(rank, self.seed, "round", r)  # same seeded A for every client this round
        else:
            start = self.global_adapter
        self.lora.set(rank, start)
        params = self.lora.activate(rank, train_a=self.method != "ffa")
        loss = local_train(self.model, params, shard, batches, self._train_cfg(), self.pad_id, self.device, self.amp)
        return self.lora.get(rank), loss

    def _client_time(self, i: int, per_client_bytes: float) -> float:
        sim = self.cfg["sim"]
        slow = {int(k): float(v) for k, v in (sim.get("slowdown") or {}).items()}.get(i, 1.0)
        compute = int(self.fl["local_steps"]) * float(self.fl["step_time_s"]) * slow
        return compute + per_client_bytes / float(sim["bandwidth_Bps"]) + 2 * float(sim["latency_s"])

    def evaluate(self, data=None) -> dict[str, float]:
        if self.method != "full":
            rank = int(self.fl["rank"]) if self.method != "flora" else self.ranks[0]
            if self.method == "flora":  # merged base + a zero-B adapter = the base
                self.lora.set(rank, self.lora.fresh(rank, self.seed, "eval"))
            else:
                self.lora.set(rank, self.global_adapter)
            self.lora.activate(rank)
        return evaluate(self.model, self.eval_data if data is None else data, self.pad_id, self.device, self.amp,
                        int(self.fl["eval_batch_size"]))

    def evaluate_all(self) -> dict[str, float]:
        """Test metrics, plus val_* metrics and the early-stopping record when a validation split exists."""
        out = self.evaluate()
        if self.val_data is not None:
            val = self.evaluate(self.val_data)
            out.update({f"val_{k}": v for k, v in val.items()})
            if self.best is None or val["ppl_mean"] < self.best["val_ppl_mean"]:
                self.best = {"round": self.committed, "val_ppl_mean": val["ppl_mean"],
                             "ppl_mean": out["ppl_mean"], "ppl_worst": out["ppl_worst"],
                             "eval": {k: v for k, v in out.items() if not k.startswith("val_")}}
        return out

    # ------------------------------------------------------------------ one round
    def run_round(self) -> dict[str, Any]:
        if self.method == "central":
            return self._central_round()
        cfg = self.cfg
        r = self.round_id
        self.round_id += 1
        t0 = time.perf_counter()
        k = int(cfg["round"]["min_participants"])
        infos = [ClientInfo(c, len(self.shards[i])) for i, c in enumerate(self.ids)]
        size = cohort_size(cfg["round"], len(infos))
        cohort = self.selector.select(infos, size, rng(self.seed, "select", r))

        drop_rng = rng(self.seed, "dropout", r)
        p_drop = float(cfg["sim"]["dropout_prob"])
        cohort_ranks = [self.ranks[self.by_id[c]] for c in cohort]
        down_total = self._bytes(cohort_ranks)["bytes_down"]
        arrivals: dict[str, float] = {}
        for cid in cohort:
            i = self.by_id[cid]
            if drop_rng.random() < p_drop:
                arrivals[cid] = math.inf
            else:
                up_i = self._bytes([self.ranks[i]])["bytes_up"]
                arrivals[cid] = self._client_time(i, down_total / len(cohort) + up_i)
        decision = decide(self.policy, arrivals, k)
        uploaded = [c for c in cohort if math.isfinite(arrivals[c])]
        b = self._bytes([self.ranks[self.by_id[c]] for c in uploaded]) if uploaded else {"bytes_up": 0.0}
        bytes_up = b["bytes_up"]
        self.cum_bytes += down_total + bytes_up
        if len(decision.accepted) == len(cohort) and decision.outcome is not Outcome.ABORT:
            round_time = max(arrivals[c] for c in decision.accepted)
        else:
            round_time = decision.deadline_s
        self.sim_clock += round_time
        self.policy.observe([a for a in arrivals.values() if math.isfinite(a)])
        row: dict[str, Any] = {
            "round_id": r, "outcome": decision.outcome.value, "cohort": len(cohort),
            "accepted": len(decision.accepted), "late": len(decision.late),
            "dropped": sum(not math.isfinite(a) for a in arrivals.values()),
            "round_time_s": round_time, "sim_clock_s": self.sim_clock,
            "bytes_down": down_total, "bytes_up": bytes_up, "cum_bytes": self.cum_bytes,
            "bytes_down_sync": self._bytes(cohort_ranks)["bytes_down_sync"],
        }
        if decision.outcome is Outcome.ABORT:
            return row

        weighting = cfg["aggregation"]["weighting"]
        states, weights, scales, losses = [], [], [], []
        acc = agg.StreamingMean() if self.method == "full" else None
        for cid in decision.accepted:
            i = self.by_id[cid]
            state, loss = self._train_client(i, r)
            w = float(len(self.shards[i])) if weighting == "samples" else 1.0
            losses.append(loss)
            if acc is not None:
                acc.add(state, self.global_state, w)
            else:
                states.append(state)
                weights.append(w)
                scales.append(self.lora.scale(self.ranks[i]))
        t_train = time.perf_counter() - t0

        if self.method == "naive":
            self.global_adapter, row["agg_error"] = agg.naive(states, weights)
            row["model_sha256"] = tensor_hash(agg.flatten(self.global_adapter))
        elif self.method == "ffa":
            self.global_adapter = agg.ffa(states, weights)
            row["model_sha256"] = tensor_hash(agg.flatten(self.global_adapter))
        elif self.method == "flora":
            deltas = agg.flora(states, weights, scales)
            self.lora.merge_(deltas)
            row["update_norm"] = float(sum(float(d.pow(2).sum()) for d in deltas.values()) ** 0.5)
            row["update_sha256"] = tensor_hash(agg.flatten(deltas))
        else:
            self.global_state = acc.result(self.global_state)
            with torch.no_grad():
                for kk, p in self.model.named_parameters():
                    p.copy_(self.global_state[kk])
        del states
        self.committed += 1
        row.update(committed_round=self.committed, train_loss=float(np.mean(losses)), train_s=t_train)
        self._maybe_eval(row)
        row["wall_s"] = time.perf_counter() - t0
        return row

    def _central_round(self) -> dict[str, Any]:
        r = self.round_id
        self.round_id += 1
        t0 = time.perf_counter()
        rank = int(self.fl["rank"])
        steps = int(self.fl["local_steps"]) * cohort_size(self.cfg["round"], len(self.ids))
        self.lora.set(rank, self.global_adapter)
        params = self.lora.activate(rank)
        if self.central_opt is None:
            self.central_opt = torch.optim.AdamW(params, lr=float(self.fl["lr"]),
                                                 weight_decay=float(self.fl["weight_decay"]))
        batches = self._batches(len(self.train_data), steps, "central", r)
        loss = local_train(self.model, params, self.train_data, batches, self._train_cfg(), self.pad_id,
                           self.device, self.amp, optimizer=self.central_opt)
        self.global_adapter = self.lora.get(rank)
        self.committed += 1
        self.sim_clock += steps * float(self.fl["step_time_s"])
        row: dict[str, Any] = {"round_id": r, "outcome": "commit", "cohort": 1, "accepted": 1,
                               "sim_clock_s": self.sim_clock, "bytes_down": 0.0, "bytes_up": 0.0, "cum_bytes": 0.0,
                               "committed_round": self.committed, "train_loss": loss,
                               "train_s": time.perf_counter() - t0,
                               "model_sha256": tensor_hash(agg.flatten(self.global_adapter))}
        self._maybe_eval(row)
        row["wall_s"] = time.perf_counter() - t0
        return row

    def _maybe_eval(self, row: dict[str, Any]) -> None:
        if self.committed % int(self.fl["eval_every"]) == 0 or self.committed == int(self.cfg["rounds"]):
            t = time.perf_counter()
            row.update(self.evaluate_all())
            row["eval_s"] = time.perf_counter() - t
        if self.device.type == "cuda":
            row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30

    def run(self, log=None, max_attempts_factor: int = 4) -> None:
        init = {"round_id": -1, "outcome": "init", "committed_round": 0, "sim_clock_s": 0.0, "cum_bytes": 0.0}
        init.update(self.evaluate_all())
        if log:
            log(init)
        target = int(self.cfg["rounds"])
        attempts = 0
        while self.committed < target and attempts < max_attempts_factor * target:
            attempts += 1
            row = self.run_round()
            if log:
                log(row)

    def final_hash(self) -> str:
        if self.method == "full":
            return tensor_hash(torch.cat([v.reshape(-1).float().cpu() for _, v in sorted(self.global_state.items())]))
        if self.method == "flora":
            ws = [self.model.get_submodule(m).base_layer.weight.detach().float().reshape(-1).cpu()
                  for m in sorted(self.shapes)]
            return tensor_hash(torch.cat(ws))
        return tensor_hash(agg.flatten(self.global_adapter))

    def manifest(self) -> dict[str, Any]:
        m = self.split.manifest(self.train_data.cat, len(CATEGORIES))
        m["categories"] = CATEGORIES
        m["n_train"], m["n_eval"] = len(self.train_data), len(self.eval_data)
        m["n_val"] = 0 if self.val_data is None else len(self.val_data)
        return m


# ------------------------------------------------------------------ CLI
def _fmt(row: dict[str, Any]) -> str:
    tag = f"r{row['round_id']:>4}"
    if row["outcome"] == "abort":
        return f"{tag} ABORT accepted={row['accepted']}"
    ev = f" ppl_mean={row['ppl_mean']:.3f} worst={row['ppl_worst']:.3f}" if "ppl_mean" in row else ""
    err = f" agg_err={row['agg_error']:.4f}" if "agg_error" in row else ""
    loss = f" loss={row['train_loss']:.4f}" if "train_loss" in row else ""
    wall = f" wall={row['wall_s']:.1f}s" if "wall_s" in row else ""
    return f"{tag} {row['outcome']}{loss}{ev}{err} MB={row['cum_bytes'] / 1e6:.1f}{wall}"


def run_one(cfg: dict[str, Any], quiet: bool = False) -> str:
    cfg = resolve(cfg)
    run = Run(cfg)
    t0 = time.perf_counter()
    fed = FedLoRA(cfg)
    run.write_json("split.json", fed.manifest())
    run.meta.update({"split_sha256": fed.split.digest(), "device": str(fed.device), "n_base_params": fed.n_full,
                     "n_adapter_params": getattr(fed, "n_adapter", 0), "setup_s": time.perf_counter() - t0})

    def log(row: dict[str, Any]) -> None:
        run.log(row)
        if not quiet:
            print(_fmt(row), flush=True)

    fed.run(log)
    final = fed.evaluate()
    extra: dict[str, Any] = {}
    if int(fed.fl["rouge_n"]) > 0:
        t = time.perf_counter()
        rl = rouge_l(fed.model, fed.tok, fed.eval_data, int(fed.fl["rouge_n"]), int(fed.fl["rouge_max_new_tokens"]),
                     fed.device, fed.amp, fed.seed)
        if rl is not None:
            extra.update(rl)
            extra["rouge_s"] = time.perf_counter() - t
    if fed.device.type == "cuda":
        extra["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    if fed.best is not None:  # early stopping on the validation split (test numbers at that round)
        extra.update(best_round=fed.best["round"], best_val_ppl_mean=fed.best["val_ppl_mean"],
                     best_ppl_mean=fed.best["ppl_mean"], best_ppl_worst=fed.best["ppl_worst"],
                     best_eval=fed.best["eval"])
    run.finish(final_ppl_mean=final["ppl_mean"], final_ppl_worst=final["ppl_worst"], final_eval=final,
               committed=fed.committed, attempts=fed.round_id, cum_bytes=fed.cum_bytes,
               final_model_sha256=fed.final_hash(), total_s=time.perf_counter() - t0, **extra)
    print(f"run {run.run_id}: ppl mean {final['ppl_mean']:.3f} worst {final['ppl_worst']:.3f} -> {run.dir}",
          flush=True)
    return run.run_id


def grid_runs(path: Path) -> tuple[str, list[tuple[str, list[str], int]]]:
    """(base config path, [(name, overrides, seed), ...]) in a stable order for SLURM array indices."""
    from dfl.grid import expand

    grid = yaml.safe_load(path.read_text())
    base = str((path.parent / grid["base"]).resolve())
    return base, [(n, ov, s) for n, ov in expand(grid) for s in grid.get("seeds", [0])]


def prefetch(models: set[str]) -> None:
    """Download models and Dolly into the HF cache (HF_HOME). Run on a node with internet access."""
    from huggingface_hub import snapshot_download

    from dfl.fedlora.data import dolly_path

    print(f"dolly: {dolly_path()}", flush=True)
    for m in sorted(models):
        if m.startswith("random:"):
            continue
        print(f"{m}: {snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])}",
              flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--grid")
    ap.add_argument("--index", type=int, help="grid: run only entry i (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--list", action="store_true", help="grid: print the entries and exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    if a.grid:
        from dfl.grid import finished

        base, entries = grid_runs(Path(a.grid))
        if a.prefetch:
            prefetch({resolve(load_config(base, [*ov, *a.overrides]))["fedlora"]["model"] for _, ov, _ in entries})
            return
        if a.list:
            for i, (n, _, s) in enumerate(entries):
                print(f"{i}\t{n}\tseed={s}\t{'done' if finished(n, s) else 'todo'}")
            return
        pick = entries if a.index is None else [entries[a.index]]
        for n, ov, s in pick:
            if finished(n, s):
                print(f"skip {n} seed={s}: already finished", flush=True)
                continue
            print(f"=== {n} seed={s}", flush=True)
            if a.dry_run:
                print("   ", " ".join(ov))
                continue
            run_one(load_config(base, [*ov, f"name={n}", f"seed={s}", *a.overrides]), a.quiet)
        return
    cfg = load_config(a.config, a.overrides)
    if a.prefetch:
        prefetch({resolve(cfg)["fedlora"]["model"]})
        return
    run_one(cfg, a.quiet)


if __name__ == "__main__":
    main(sys.argv[1:])

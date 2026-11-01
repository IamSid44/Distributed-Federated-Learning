"""E10: federated fine-tuning of a small LLM, one text domain per client, in emulation.

    python -m dfl.fedlora.run --config experiments/e10/base.yaml fedlora.method=ffa fedlora.r=8

fedlora.method:
  naive | ffa   LoRATrainer + sample-weighted fixed-point FedAvg on the flat adapter
  flora         fresh adapters every round, stacked (= summed products) and merged into the base
  full          full fine-tune, FedAvg of every weight (the bytes reference)
  local         each client fine-tunes its own adapter and never shares it (no federation)

Logs per-domain perplexity on held-out text, bytes per round and wall clock per round; at the
end, greedy completions of one prompt per domain before and after.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import set_global_determinism, torch_gen
from dfl.common.serialize import load_vector
from dfl.config import load_config
from dfl.data.split import client_id
from dfl.fedlora.data import load_domain
from dfl.fedlora.lora import LoRATrainer, flatten, lm_loss, load_base, perplexity, unflatten_
from dfl.interfaces import RoundContext, Shard, WeightedInput
from dfl.plugins.aggregators.fedavg import FedAvg
from dfl.runs import Run

PROMPTS = {
    "math": "Question: A baker makes 24 muffins and packs them in boxes of 4. Each box sells for $3. "
            "How much money does the baker make?\nAnswer:",
    "code": "# Write a python function to count the vowels in a string.\n",
    "medical": "Obstructive sleep apnea is associated with",
    "encyclopedia": " = Isaac Newton = \n",
    "dialogue": "user: What are some tips for staying focused while working from home?\nassistant:",
    "news": "Oil prices rose on Tuesday after",
}


@torch.no_grad()
def complete(model, tok, prompt: str, device, n: int = 60) -> str:
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        out = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--quiet", action="store_true")  # accepted for dfl.grid; progress lines are short
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    fl = cfg["fedlora"]
    seed, method = int(cfg["seed"]), fl["method"]
    set_global_determinism(seed)  # also pins the cuBLAS workspace, before any CUDA work
    torch.use_deterministic_algorithms(True, warn_only=True)  # a few LM kernels have no deterministic variant
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    domains = list(fl["domains"])

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(fl["model"])
    data = {d: load_domain(fl["model"], d, int(fl["seq_len"]), int(fl["n_train"]), int(fl["n_test"]), tok)
            for d in domains}
    shards = [Shard(client_id(i), data[d]["train"], torch.zeros(len(data[d]["train"]))) for i, d in enumerate(domains)]
    run = Run(cfg)
    bpp = int(cfg["comm"]["bytes_per_param"])

    # --------------------------------------------------------------- set up per method
    if method == "full":
        # bf16 weights and grads on the GPU, fp32 master weights and the SGD step on the CPU: an fp32
        # model plus its gradients does not fit next to the activations in 8 GB.
        model = load_base(fl["model"], device)
        for prm in model.parameters():
            prm.requires_grad_(True)
        keys = [k for k, _ in model.named_parameters()]
        global_state = {k: p.detach().float().cpu() for k, p in model.named_parameters()}
        master = {k: torch.empty_like(v) for k, v in global_state.items()}
        n_shared = sum(v.numel() for v in global_state.values())
    else:
        tcfg = dict(fl)
        if method in ("flora", "local"):
            tcfg["method"] = "naive"
        trainer = LoRATrainer(tcfg, device, seed)
        model, loras = trainer.model, trainer.loras
        init = (cfg.get("init") or {}).get("model_path")
        global_vec = load_vector(init) if init else trainer.init_model(seed)
        n_shared = global_vec.numel()
        if method == "local":
            local_vecs = {s.client_id: global_vec.clone() for s in shards}
        if method == "flora":
            masters = {name: ly.base.weight.detach().float().clone() for name, ly in loras}
    k = len(shards)
    size_up = n_shared * bpp
    size_down = k * size_up if method == "flora" else size_up
    weights = {s.client_id: float(len(s)) for s in shards}

    def evaluate(tag: int) -> dict[str, float]:
        if method in ("naive", "ffa"):
            trainer.load(global_vec)
        elif method == "flora":
            unflatten_(loras, "b", torch.zeros(sum(ly.B.numel() for _, ly in loras)))
        out = {}
        for d in domains:
            out[f"ppl_{d}"] = perplexity(model, data[d]["test"], device)["ppl"]
        out["ppl_mean"] = math.exp(sum(math.log(v) for v in out.values()) / len(domains))
        return out

    def eval_local() -> dict[str, float]:
        """Each client's own adapter on its own domain, and on average over the other domains."""
        own, other = [], []
        for i, s in enumerate(shards):
            unflatten_(loras, "ab", local_vecs[s.client_id])
            for j, d in enumerate(domains):
                p = perplexity(model, data[d]["test"], device)["ppl"]
                (own if i == j else other).append(math.log(p))
        return {"ppl_own_domain": math.exp(sum(own) / len(own)), "ppl_other_domains": math.exp(sum(other) / len(other))}

    before = {}  # the base model's completions: adapters at zero (B = 0 makes B A vanish)
    if method != "full":
        unflatten_(loras, "b", torch.zeros(sum(ly.B.numel() for _, ly in loras)))
    for d in domains:
        before[d] = complete(model, tok, PROMPTS[d], device)
    row0 = {"round_id": -1, "committed_round": 0, **evaluate(0)}
    run.log(row0)
    print(f"round  0  ppl_mean={row0['ppl_mean']:.2f}", flush=True)

    rounds, cum_bytes = int(cfg["rounds"]), 0
    for r in range(rounds):
        t0 = time.perf_counter()
        losses = []
        if method in ("naive", "ffa"):
            inputs = []
            for s in shards:
                ctx = RoundContext(r, seed, global_vec, cfg, client_id=s.client_id, n_samples=len(s))
                delta, n_k, loss = trainer.train(global_vec, s, ctx)
                inputs.append(WeightedInput(s.client_id, delta, float(n_k)))
                losses.append(loss)
            agg = FedAvg(int(cfg["aggregation"]["fixed_point_bits"])).aggregate(
                sorted(inputs, key=lambda i: i.source_id), RoundContext(r, seed, global_vec, cfg))
            global_vec = global_vec + agg.float()
        elif method == "local":
            for s in shards:
                ctx = RoundContext(r, seed, local_vecs[s.client_id], cfg, client_id=s.client_id, n_samples=len(s))
                delta, _, loss = trainer.train(local_vecs[s.client_id], s, ctx)
                local_vecs[s.client_id] = local_vecs[s.client_id] + delta
                losses.append(loss)
        elif method == "flora":
            total_w = sum(weights.values())
            merged = {name: torch.zeros_like(w) for name, w in masters.items()}
            for s in shards:
                for name, ly in loras:  # fresh adapter: A from (seed, client, round), B = 0
                    g = torch_gen(seed, "flora_A", s.client_id, r, name)
                    bound = 1.0 / math.sqrt(ly.A.shape[1])
                    with torch.no_grad():
                        ly.A.copy_(((torch.rand(ly.A.shape, generator=g) * 2 - 1) * bound).to(ly.A.device))
                        ly.B.zero_()
                start = flatten(loras, "ab").cpu()
                ctx = RoundContext(r, seed, start, cfg, client_id=s.client_id, n_samples=len(s))
                delta, _, loss = trainer.train(start, s, ctx)
                losses.append(loss)
                p = weights[s.client_id] / total_w
                for name, ly in loras:  # stacking [B_1..B_k][A_1;..;A_k] with p_k on B = sum p_k B_k A_k
                    merged[name] += p * ly.scale * (ly.B.detach().float() @ ly.A.detach().float())
            for name, ly in loras:
                masters[name] += merged[name]
                with torch.no_grad():
                    ly.base.weight.copy_(masters[name].to(ly.base.weight.dtype))
        elif method == "full":
            acc = {kk: torch.zeros_like(v) for kk, v in global_state.items()}
            total_w = sum(weights.values())
            params = dict(model.named_parameters())
            lr = float(fl["full_lr"])
            for s in shards:
                with torch.no_grad():
                    for kk in keys:
                        master[kk].copy_(global_state[kk])
                        params[kk].copy_(master[kk].to(device, params[kk].dtype))
                model.train()
                gen = torch_gen(seed, "lora_batches", s.client_id, r)
                tl = 0.0
                for _ in range(int(fl["local_steps"])):
                    idx = torch.randint(0, len(s), (int(fl["batch_size"]),), generator=gen)
                    loss = lm_loss(model, s.x[idx].to(device))
                    model.zero_grad(set_to_none=True)
                    loss.backward()
                    with torch.no_grad():  # plain SGD on the fp32 master, then refresh the bf16 copy
                        for kk in keys:
                            g = params[kk].grad
                            if g is None:
                                continue
                            master[kk].add_(g.float().cpu(), alpha=-lr)
                            params[kk].copy_(master[kk].to(device, params[kk].dtype))
                    tl += float(loss.detach())
                model.zero_grad(set_to_none=True)
                losses.append(tl / int(fl["local_steps"]))
                p = weights[s.client_id] / total_w
                for kk in keys:
                    acc[kk].add_(master[kk] - global_state[kk], alpha=p)
            with torch.no_grad():
                for kk in keys:
                    global_state[kk] += acc[kk]
                    params[kk].copy_(global_state[kk].to(device, params[kk].dtype))
            del acc
        cum_bytes += k * (size_up + size_down) if method != "local" else 0
        row = {"round_id": r, "committed_round": r + 1, "train_loss": sum(losses) / len(losses),
               "round_wall_s": time.perf_counter() - t0, "bytes_up": k * size_up if method != "local" else 0,
               "bytes_down": k * size_down if method != "local" else 0, "cum_bytes": cum_bytes}
        if (r + 1) % int(fl["eval_every"]) == 0 or r + 1 == rounds:
            row.update(eval_local() if method == "local" else evaluate(r + 1))
        run.log(row)
        ppl = f" ppl_mean={row['ppl_mean']:.2f}" if "ppl_mean" in row else ""
        print(f"round {r + 1:>2} loss={row['train_loss']:.3f} wall={row['round_wall_s']:.1f}s{ppl}", flush=True)

    final = run_final = {}
    if method != "local":
        final = evaluate(rounds)
        if method in ("naive", "ffa"):
            trainer.load(global_vec)
        demo = {d: {"prompt": PROMPTS[d], "before": before[d], "after": complete(model, tok, PROMPTS[d], device)}
                for d in domains}
        run.write_json("demo.json", demo)
        if method in ("naive", "ffa"):
            torch.save(global_vec, run.dir / "adapter.pt")
            run_final = {"adapter_sha256": tensor_hash(global_vec)}
    else:
        final = eval_local()
    run.finish(method=method, r=int(fl["r"]), shared_params=n_shared, bytes_up_per_client=size_up,
               bytes_down_per_client=size_down, before=row0, final=final, **run_final)
    print(f"run {run.run_id}: {method} r={fl['r']} {final} -> {run.dir}", flush=True)
    return run.run_id


if __name__ == "__main__":
    main(sys.argv[1:])

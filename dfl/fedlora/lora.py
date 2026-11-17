"""LoRA on the attention projections of a causal LM, and a Trainer plugin over flat adapter vectors
(the deployed FedLoRA path: dfl.workloads, dfl.fedlora.run_flat; config `fedlora.deploy.*`).

Our own small LoRA layer rather than a fine-tuning framework, because the three federated variants
need direct control over which factors train and how they are flattened:

  naive   A and B train; the server averages A and B separately (FedAvg on [A, B]). The average
          of products is not the product of averages, so this aggregation is inexact.
  ffa     FFA-LoRA (Sun et al. 2024): A is frozen at a seed-derived init shared by everyone, only B
          trains, so averaging B averages the update  B A  exactly. Half the bytes.
  flora   FLoRA (Wang et al. 2024): clients train fresh adapters each round; the server stacks
          them, which equals summing  p_k B_k A_k  exactly, and merges that into the base weights.
          (Handled by dfl.fedlora.run_flat; the stacked rank grows with the number of clients.)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from dfl.common.seeds import derive_seed, torch_gen
from dfl.interfaces import RoundContext, Shard, Trainer, Vector

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(r, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale

    def init_A(self, seed: int, name: str) -> None:
        """Kaiming-uniform A (bound 1/sqrt(fan_in)), the usual LoRA init, from the root seed."""
        g = torch_gen(seed, "lora_A", name)
        bound = 1.0 / math.sqrt(self.A.shape[1])
        with torch.no_grad():
            self.A.copy_((torch.rand(self.A.shape, generator=g) * 2 - 1) * bound)
            self.B.zero_()


def load_base(name: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    model.config.use_cache = False
    return model


def inject(model: nn.Module, r: int, alpha: float, targets=TARGETS) -> list[tuple[str, LoRALinear]]:
    """Wrap every target projection; returns the LoRA layers in a fixed (sorted by name) order."""
    for p in model.parameters():
        p.requires_grad_(False)
    found = [(n, m) for n, m in model.named_modules() if n.rsplit(".", 1)[-1] in targets and isinstance(m, nn.Linear)]
    out = []
    for name, lin in sorted(found):
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        lora = LoRALinear(lin, r, alpha)
        setattr(parent, name.rsplit(".", 1)[1], lora)
        out.append((name, lora))
    return out


def flatten(loras, kind: str) -> torch.Tensor:
    parts = []
    for _, ly in loras:
        if kind in ("ab", "a"):
            parts.append(ly.A.detach().reshape(-1))
        if kind in ("ab", "b"):
            parts.append(ly.B.detach().reshape(-1))
    return torch.cat(parts).float()


def unflatten_(loras, kind: str, vec: torch.Tensor) -> None:
    off = 0
    with torch.no_grad():
        for _, ly in loras:
            for p in ([ly.A] if kind in ("ab", "a") else []) + ([ly.B] if kind in ("ab", "b") else []):
                n = p.numel()
                p.copy_(vec[off : off + n].view_as(p).to(p.device, p.dtype))
                off += n
    if off != vec.numel():
        raise ValueError(f"adapter vector has {vec.numel()} values, layers need {off}")


def lm_loss(model: nn.Module, xb: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xb.is_cuda):
        logits = model(input_ids=xb).logits[:, :-1]
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))


@torch.no_grad()
def perplexity(model: nn.Module, blocks: torch.Tensor, device: torch.device, bs: int = 8) -> dict[str, float]:
    model.eval()
    nll, n, correct = 0.0, 0, 0
    for i in range(0, len(blocks), bs):
        xb = blocks[i : i + bs].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xb.is_cuda):
            logits = model(input_ids=xb).logits[:, :-1].float()
        tgt = xb[:, 1:]
        nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum"))
        correct += int((logits.argmax(-1) == tgt).sum())
        n += tgt.numel()
    return {"loss": nll / n, "ppl": math.exp(nll / n), "accuracy": correct / n}


class LoRATrainer(Trainer):
    """Trainer plugin over flat adapter vectors: [A, B] per layer (naive) or [B] per layer (ffa).

    cfg (the flat `fedlora.deploy` block, dfl.fedlora.deploy_cfg): model, method, r, alpha, lr, local_steps,
    batch_size.
    A shard's x holds token blocks [n, L]; y is unused.
    """

    def __init__(self, cfg: dict, device: torch.device | str, seed: int):
        self.cfg = cfg
        self.device = torch.device(device)
        self.seed = seed
        self.kind = "b" if cfg["method"] == "ffa" else "ab"
        self.model = load_base(cfg["model"], self.device)
        self.loras = inject(self.model, int(cfg["r"]), float(cfg["alpha"]))
        self._reset_A()

    def _reset_A(self) -> None:
        for name, ly in self.loras:
            ly.init_A(self.seed, name)

    def init_model(self, seed: int) -> Vector:
        self._reset_A()
        return flatten(self.loras, self.kind).cpu()

    def load(self, state: Vector) -> None:
        if self.kind == "b":
            self._reset_A()  # FFA: A is the frozen shared init
        unflatten_(self.loras, self.kind, state)

    def train(self, model_state: Vector, shard: Shard, ctx: RoundContext) -> tuple[Vector, int, float]:
        c = self.cfg
        self.load(model_state)
        params = [p for _, ly in self.loras for p in ([ly.B] if self.kind == "b" else [ly.A, ly.B])]
        for p in params:
            p.requires_grad_(True)
        self.model.train()
        opt = torch.optim.AdamW(params, lr=float(c["lr"]), weight_decay=0.0)
        gen = torch_gen(ctx.root_seed, "lora_batches", shard.client_id, ctx.round_id)
        n, bs = len(shard), int(c["batch_size"])
        total = 0.0
        for _ in range(int(c["local_steps"])):
            idx = torch.randint(0, n, (bs,), generator=gen)
            loss = lm_loss(self.model, shard.x[idx].to(self.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach())
        for p in params:
            p.requires_grad_(False)
        delta = flatten(self.loras, self.kind).cpu() - model_state.cpu()
        return delta, n, total / max(int(c["local_steps"]), 1)

    def evaluate(self, model_state: Vector, x, y=None) -> dict[str, float]:
        self.load(model_state)
        return perplexity(self.model, x, self.device)


def seed_for(cfg: dict) -> int:
    return derive_seed(int(cfg["seed"]), "fedlora")

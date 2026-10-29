"""Local SGD trainer, with an optional FedProx proximal term."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from dfl.common.flat import flatten_state, load_flat_
from dfl.common.seeds import derive_seed, torch_gen
from dfl.interfaces import RoundContext, Shard, Trainer, Vector
from dfl.plugins.trainers.models import build_model


class SGDTrainer(Trainer):
    """E local epochs of mini-batch SGD over the client's shard.

    cfg keys (under `train`): model, local_epochs, batch_size, lr, momentum,
    weight_decay, prox_mu (0 disables FedProx), eval_batch_size.
    """

    def __init__(self, cfg: dict, in_ch: int, num_classes: int, device: str | torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = build_model(cfg["model"], in_ch, num_classes).to(self.device)
        self.in_ch = in_ch
        self.num_classes = num_classes

    def init_model(self, seed: int) -> Vector:
        torch.manual_seed(derive_seed(seed, "init_model"))
        fresh = build_model(self.cfg["model"], self.in_ch, self.num_classes)
        return flatten_state(fresh).to(self.device)

    def train(self, model_state: Vector, shard: Shard, ctx: RoundContext) -> tuple[Vector, int, float]:
        c = self.cfg
        model = self.model
        load_flat_(model, model_state)
        model.train()

        mu = float(c.get("prox_mu", 0.0))
        anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
        opt = torch.optim.SGD(
            model.parameters(),
            lr=float(c["lr"]),
            momentum=float(c.get("momentum", 0.0)),
            weight_decay=float(c.get("weight_decay", 0.0)),
        )

        n = len(shard)
        bs = int(c["batch_size"])
        # Batch order comes from (root seed, client, round), never from global RNG state.
        gen = torch_gen(ctx.root_seed, "batches", shard.client_id, ctx.round_id)
        total_loss, steps = 0.0, 0
        max_steps = c.get("max_local_steps")  # FedSGD-style runs cap the steps
        should_stop = ctx.extra.get("should_stop")  # deployment: abandon work for a superseded round

        def done() -> bool:
            return (max_steps is not None and steps >= int(max_steps)) or bool(should_stop and should_stop())

        for _ in range(int(c["local_epochs"])):
            if done():
                break
            perm = torch.randperm(n, generator=gen).to(self.device)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                xb, yb = shard.x[idx], shard.y[idx]
                loss = F.cross_entropy(model(xb), yb)
                if anchor is not None:
                    prox = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor, strict=True))
                    loss = loss + 0.5 * mu * prox
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += float(loss.detach())
                steps += 1
                if done():
                    break

        delta = flatten_state(model) - model_state
        return delta, n, total_loss / max(steps, 1)

    @torch.no_grad()
    def evaluate(self, model_state: Vector, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
        model = self.model
        load_flat_(model, model_state)
        model.eval()
        bs = int(self.cfg.get("eval_batch_size", 2048))
        loss_sum, correct = 0.0, 0
        for start in range(0, len(y), bs):
            out = model(x[start : start + bs])
            yb = y[start : start + bs]
            loss_sum += float(F.cross_entropy(out, yb, reduction="sum"))
            correct += int((out.argmax(1) == yb).sum())
        return {"loss": loss_sum / len(y), "accuracy": correct / len(y)}

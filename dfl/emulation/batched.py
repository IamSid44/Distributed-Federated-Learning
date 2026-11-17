"""Batched emulation (WP7): train many clients at once with torch.func.

The cohort's models are stacked into one parameter batch [C, ...]; one vmapped
forward/backward does a local SGD step for every client. The semantics are those of
SGDTrainer.train: the same per-client batch order (torch_gen(root, "batches", client, round),
one randperm per epoch), partial last batches, momentum, weight decay, the FedProx term and
max_local_steps. Results are allclose to the sequential trainer, not bit-identical: the
vmapped kernels reduce in a different order.

Uneven shards: every client's step s reads a row of a global index tensor [C, S, B] into the
chunk's concatenated data, padded with -1; padded samples get weight 0 in the loss (partial
batches) and clients are sorted by step count, so the clients still active at step s are a
prefix of the batch and only that prefix is stepped (the step-active mask). The cohort is
processed in chunks of `emulation.chunk` clients to bound memory.

Models with buffers (BatchNorm running statistics) or dropout are not supported:
`BatchedTrainer.maybe` logs why and returns None, and the caller keeps the sequential path.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call, grad_and_value, vmap

from dfl.common.seeds import torch_gen
from dfl.interfaces import RoundContext, Shard
from dfl.plugins.trainers.sgd import SGDTrainer

log = logging.getLogger(__name__)

EVAL_SAMPLE_BUDGET = 8192  # models x eval samples per vmapped forward


def unsupported_reason(model: nn.Module) -> str | None:
    """Why `model` cannot be trained functionally with identical semantics, or None if it can."""
    if any(True for _ in model.buffers()):
        return "model has buffers (e.g. BatchNorm running statistics)"
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            return "model has BatchNorm"
        if isinstance(m, nn.modules.dropout._DropoutNd):
            return "model has dropout (per-client randomness would differ from the sequential trainer)"
    if list(model.state_dict()) != [n for n, _ in model.named_parameters()]:
        return "state_dict is not exactly the parameter list"
    return None


class BatchedTrainer:
    """Trains a list of clients with one vmapped SGD step per local step, chunk by chunk."""

    def __init__(self, trainer: SGDTrainer, chunk: int = 256):
        reason = unsupported_reason(trainer.model)
        if reason is not None:
            raise ValueError(f"batched emulation unsupported: {reason}")
        self.trainer = trainer
        self.cfg = trainer.cfg
        self.device = trainer.device
        self.model = trainer.model
        self.chunk = max(1, int(chunk))
        self.names = [n for n, _ in self.model.named_parameters()]
        self.shapes = [tuple(p.shape) for _, p in self.model.named_parameters()]
        self.numels = [p.numel() for _, p in self.model.named_parameters()]
        self.mu = float(self.cfg.get("prox_mu", 0.0))
        anchor_dim = 0 if self.mu > 0 else None
        self._step = vmap(grad_and_value(self._loss), in_dims=(0, anchor_dim, 0, 0, 0))
        self._forward = vmap(self._logits, in_dims=(0, None))

    @classmethod
    def maybe(cls, trainer: SGDTrainer, chunk: int = 256) -> BatchedTrainer | None:
        """A BatchedTrainer, or None (with a logged warning) when the model needs the sequential path."""
        reason = unsupported_reason(trainer.model)
        if reason is not None:
            log.warning("emulation.batched requested but %s; falling back to sequential training", reason)
            return None
        return cls(trainer, chunk)

    # ------------------------------------------------------------------ functional model
    def _logits(self, params: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        return functional_call(self.model, params, (x,))

    def _loss(self, params: dict[str, torch.Tensor], anchor: dict[str, torch.Tensor] | None,
              x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(self._logits(params, x), y, reduction="none")
        loss = (ce * w).sum() / w.sum().clamp(min=1.0)  # the mean over the batch's real samples
        if anchor is not None:
            prox = sum(((params[n] - anchor[n]) ** 2).sum() for n in self.names)
            loss = loss + 0.5 * self.mu * prox
        return loss

    def _unflatten(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        """[C, P] -> {name: [C, *shape]}, each a fresh contiguous tensor."""
        c = flat.shape[0]
        parts = flat.split(self.numels, dim=1)
        return {n: p.reshape(c, *s).clone() for n, p, s in zip(self.names, parts, self.shapes, strict=True)}

    # ------------------------------------------------------------------ batch order
    def _steps(self, n: int, client: str, ctx: RoundContext) -> torch.Tensor:
        """The client's local-index batches [steps, B], -1 padded: exactly SGDTrainer's order."""
        c = self.cfg
        bs = int(c["batch_size"])
        max_steps = c.get("max_local_steps")
        cap = math.inf if max_steps is None else int(max_steps)
        gen = torch_gen(ctx.root_seed, "batches", client, ctx.round_id)
        per_epoch = math.ceil(n / bs)
        epochs = []
        done = 0
        for _ in range(int(c["local_epochs"])):
            if done >= cap or per_epoch == 0:
                break
            perm = torch.randperm(n, generator=gen)
            pad = torch.full((per_epoch * bs,), -1, dtype=torch.long)
            pad[:n] = perm
            epochs.append(pad.view(per_epoch, bs))
            done += per_epoch
        if not epochs:
            return torch.empty(0, bs, dtype=torch.long)
        steps = torch.cat(epochs)
        return steps[: int(min(len(steps), cap))]

    # ------------------------------------------------------------------ training
    def train_many(self, start: torch.Tensor, shards: Sequence[Shard],
                   ctxs: Sequence[RoundContext]) -> tuple[torch.Tensor, list[int], list[float]]:
        """Train every shard from `start` ([P], shared, or [C, P], per client).

        Returns (deltas [C, P], n_k per client, mean training loss per client), in input order.
        """
        if len(shards) != len(ctxs):
            raise ValueError("one RoundContext per shard")
        n_clients = len(shards)
        p = sum(self.numels)
        start = start.to(self.device, torch.float32)
        if start.dim() == 1:
            start = start.unsqueeze(0).expand(n_clients, p)
        if start.shape != (n_clients, p):
            raise ValueError(f"start must be [{p}] or [{n_clients}, {p}], got {tuple(start.shape)}")
        deltas = torch.empty(n_clients, p, device=self.device)
        losses = [0.0] * n_clients
        if n_clients == 0:
            return deltas, [], []
        plans = [self._steps(len(s), s.client_id, ctx) for s, ctx in zip(shards, ctxs, strict=True)]
        # Longest first, so the clients still active at any step are a prefix of the chunk.
        order = sorted(range(n_clients), key=lambda i: -len(plans[i]))
        for lo in range(0, n_clients, self.chunk):
            ids = order[lo : lo + self.chunk]
            d, ls = self._train_chunk(start[ids], [shards[i] for i in ids], [plans[i] for i in ids])
            deltas[ids] = d
            for i, loss in zip(ids, ls, strict=True):
                losses[i] = loss
        return deltas, [len(s) for s in shards], losses

    def _train_chunk(self, start: torch.Tensor, shards: list[Shard],
                     plans: list[torch.Tensor]) -> tuple[torch.Tensor, list[float]]:
        c = self.cfg
        lr = float(c["lr"])
        momentum = float(c.get("momentum", 0.0))
        wd = float(c.get("weight_decay", 0.0))
        n_c = len(shards)
        bs = int(c["batch_size"])
        n_steps = [len(pl) for pl in plans]  # non-increasing
        total = n_steps[0]

        # Global index tensor [C, S, B] into the chunk's concatenated data, -1 padded.
        offsets = [0]
        for s in shards[:-1]:
            offsets.append(offsets[-1] + len(s))
        idx = torch.full((n_c, total, bs), -1, dtype=torch.long)
        for j, (pl, off) in enumerate(zip(plans, offsets, strict=True)):
            if len(pl):
                idx[j, : len(pl)] = torch.where(pl >= 0, pl + off, pl)
        idx = idx.to(self.device)
        x_all = torch.cat([s.x.to(self.device) for s in shards])
        y_all = torch.cat([s.y.to(self.device) for s in shards])

        params = self._unflatten(start)
        anchor = {n: v.clone() for n, v in params.items()} if self.mu > 0 else None
        bufs = {n: torch.zeros_like(v) for n, v in params.items()} if momentum else None
        loss_sum = torch.zeros(n_c, dtype=torch.float64, device=self.device)

        active = n_c
        for s in range(total):
            while n_steps[active - 1] <= s:  # step-active mask: the clients done by now drop off the end
                active -= 1
            k = active
            ix = idx[:k, s]
            w = (ix >= 0).to(x_all.dtype)
            safe = ix.clamp(min=0)
            p_k = {n: v[:k] for n, v in params.items()}
            a_k = None if anchor is None else {n: v[:k] for n, v in anchor.items()}
            grads, loss = self._step(p_k, a_k, x_all[safe], y_all[safe], w)
            loss_sum[:k] += loss.detach().double()
            with torch.no_grad():
                # torch.optim.SGD (dampening 0, no Nesterov), in the same operation order.
                for n in self.names:
                    g = grads[n]
                    if wd:
                        g = g.add(p_k[n], alpha=wd)
                    if bufs is not None:
                        buf = bufs[n][:k]
                        buf.mul_(momentum).add_(g)
                        g = buf
                    p_k[n].add_(g, alpha=-lr)

        flat = torch.cat([params[n].reshape(n_c, -1) for n in self.names], dim=1)
        steps_t = torch.tensor([max(m, 1) for m in n_steps], dtype=torch.float64, device=self.device)
        return flat - start, (loss_sum / steps_t).tolist()

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate_many(self, models: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> list[dict[str, float]]:
        """SGDTrainer.evaluate for every row of `models` [C, P] on the same test set."""
        models = models.to(self.device, torch.float32)
        if models.dim() == 1:
            models = models.unsqueeze(0)
        bs = int(self.cfg.get("eval_batch_size", 2048))
        per = max(1, min(self.chunk, EVAL_SAMPLE_BUDGET // bs))
        bs = max(1, min(bs, EVAL_SAMPLE_BUDGET // per))
        out: list[dict[str, float]] = []
        for lo in range(0, len(models), per):
            params = self._unflatten(models[lo : lo + per])
            m = params[self.names[0]].shape[0]
            loss_sum = torch.zeros(m, dtype=torch.float64, device=self.device)
            correct = torch.zeros(m, dtype=torch.long, device=self.device)
            for s in range(0, len(y), bs):
                xb, yb = x[s : s + bs], y[s : s + bs]
                logits = self._forward(params, xb)  # [m, b, K]
                ce = F.cross_entropy(logits.flatten(0, 1), yb.repeat(m), reduction="none").view(m, -1)
                loss_sum += ce.double().sum(1)
                correct += (logits.argmax(-1) == yb).sum(1)
            out += [{"loss": float(ls) / len(y), "accuracy": int(cr) / len(y)}
                    for ls, cr in zip(loss_sum.tolist(), correct.tolist(), strict=True)]
        return out

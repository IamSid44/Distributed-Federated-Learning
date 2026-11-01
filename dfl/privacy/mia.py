"""Loss-threshold membership inference (Yeom et al. 2018), at the sample and the client level.

A model tends to have lower loss on data it trained on. The attack scores each candidate by
its negative loss under the final global model; AUC 0.5 means it cannot tell members from
non-members.

  sample level  members: training samples of clients that took part in some round;
                non-members: test samples (same distribution, never trained on)
  client level  a "client" is scored by its mean loss; members: participating clients' shards;
                non-members: test samples cut into pseudo-clients of the same size
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from dfl.common.flat import load_flat_
from dfl.common.seeds import rng


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a member > score of a non-member), ties counted half (Mann-Whitney U)."""
    scores = np.concatenate([pos, neg])
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


@torch.no_grad()
def per_sample_loss(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = [F.cross_entropy(model(x[i : i + bs]), y[i : i + bs], reduction="none") for i in range(0, len(y), bs)]
    return torch.cat(out).double().cpu().numpy()


def loss_threshold(trainer, global_model: torch.Tensor, member_shards: list, x_test: torch.Tensor,
                   y_test: torch.Tensor, seed: int, n_samples: int = 10000) -> dict[str, float]:
    model = trainer.model
    load_flat_(model, global_model)
    out: dict[str, float] = {}
    if not member_shards:
        return out
    member_losses = [per_sample_loss(model, s.x, s.y) for s in member_shards]
    test_losses = per_sample_loss(model, x_test, y_test)

    pool = np.concatenate(member_losses)
    r = rng(seed, "mia")
    m = r.choice(len(pool), size=min(n_samples, len(pool)), replace=False)
    t = r.choice(len(test_losses), size=min(n_samples, len(test_losses)), replace=False)
    out["mia_auc_sample"] = auc(-pool[m], -test_losses[t])

    size = int(np.median([len(s) for s in member_shards]))
    perm = r.permutation(len(test_losses))
    pseudo = [test_losses[perm[i : i + size]].mean() for i in range(0, len(perm) - size + 1, size)]
    members = np.array([lv.mean() for lv in member_losses])
    if len(members) > len(pseudo):
        members = members[r.choice(len(members), size=len(pseudo), replace=False)]
    out["mia_auc_client"] = auc(-members, -np.array(pseudo))
    out["mia_member_clients"] = float(len(member_shards))
    return out

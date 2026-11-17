"""Local training and evaluation for causal LMs.

The loss is computed from the decoder's hidden states at label positions only, so the
[batch, seq, vocab] logits tensor (151k-word vocabulary) is never materialised for prompt tokens.
Batch order: one randperm per pass over the shard from torch_gen(root, "batches", cid, round),
the same convention as SGDTrainer.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dfl.fedlora.data import CATEGORIES, Tokenized, prompt_of
from dfl.fedlora.model import lm_parts


def batch_order(n: int, batch_size: int, steps: int, gen: torch.Generator) -> list[torch.Tensor]:
    """`steps` index batches, drawing a fresh permutation whenever the shard runs out."""
    out, pool = [], torch.empty(0, dtype=torch.long)
    for _ in range(steps):
        while len(pool) < batch_size:
            pool = torch.cat([pool, torch.randperm(n, generator=gen)])
        out.append(pool[:batch_size])
        pool = pool[batch_size:]
    return out


def collate(data: Tokenized, idx: Iterable[int], pad_id: int, device: torch.device,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded (input_ids, attention_mask, labels); labels are -100 on prompt and padding."""
    idx = [int(i) for i in idx]
    t = max(len(data.ids[i]) for i in idx)
    ids = torch.full((len(idx), t), pad_id, dtype=torch.long)
    att = torch.zeros((len(idx), t), dtype=torch.long)
    lab = torch.full((len(idx), t), -100, dtype=torch.long)
    for row, i in enumerate(idx):
        x = data.ids[i]
        ids[row, : len(x)] = x
        att[row, : len(x)] = 1
        lab[row, int(data.prompt_len[i]) : len(x)] = x[int(data.prompt_len[i]) :]
    return ids.to(device), att.to(device), lab.to(device)


def autocast(device: torch.device, enabled: bool) -> contextlib.AbstractContextManager:
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def token_losses(model: Any, ids: torch.Tensor, att: torch.Tensor, lab: torch.Tensor,
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """(CE of each label token, [batch, seq-1] mask of where those tokens sit), next-token shifted."""
    decoder, head = lm_parts(model)
    h = decoder(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    target = lab[:, 1:]
    mask = target != -100
    logits = head(h[:, :-1][mask]).float()
    return F.cross_entropy(logits, target[mask], reduction="none"), mask


def local_train(model: Any, params: list[torch.nn.Parameter], data: Tokenized, batches: list[torch.Tensor],
                tc: dict[str, Any], pad_id: int, device: torch.device, amp: bool,
                optimizer: torch.optim.Optimizer | None = None) -> float:
    """AdamW over `batches` (a fresh optimizer unless one is passed). Returns the mean token loss."""
    opt = optimizer or torch.optim.AdamW(params, lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]),
                                         betas=(0.9, 0.999))
    micro = int(tc["micro_batch"] or len(batches[0]))
    model.train()
    losses = []
    for b in batches:
        opt.zero_grad(set_to_none=True)
        lab_all = [len(data.ids[int(i)]) - int(data.prompt_len[int(i)]) for i in b]
        n_tok = max(sum(lab_all), 1)
        total = 0.0
        for s in range(0, len(b), micro):
            ids, att, lab = collate(data, b[s : s + micro], pad_id, device)
            with autocast(device, amp):
                ce, _ = token_losses(model, ids, att, lab)
            loss = ce.sum() / n_tok
            loss.backward()
            total += float(loss.detach())
        if tc.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(params, float(tc["grad_clip"]))
        opt.step()
        losses.append(total)
    opt.zero_grad(set_to_none=True)
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate(model: Any, data: Tokenized, pad_id: int, device: torch.device, amp: bool, batch_size: int,
             ) -> dict[str, float]:
    """Held-out token loss and perplexity per category, plus their mean over categories and the worst."""
    model.eval()
    sums = np.zeros(len(CATEGORIES))
    counts = np.zeros(len(CATEGORIES))
    order = np.argsort([len(x) for x in data.ids])  # similar lengths per batch: less padding
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        ids, att, lab = collate(data, idx, pad_id, device)
        with autocast(device, amp):
            ce, mask = token_losses(model, ids, att, lab)
        full = torch.zeros(mask.shape, device=ce.device)
        full[mask] = ce
        per_row = full.sum(dim=1).cpu().numpy()
        n_row = mask.sum(dim=1).cpu().numpy()
        np.add.at(sums, data.cat[idx], per_row)
        np.add.at(counts, data.cat[idx], n_row)
    out: dict[str, float] = {}
    ppl = []
    for c, name in enumerate(CATEGORIES):
        if counts[c] == 0:
            continue
        loss = sums[c] / counts[c]
        out[f"loss_{name}"] = float(loss)
        out[f"ppl_{name}"] = float(math.exp(loss))
        ppl.append(out[f"ppl_{name}"])
    present = [k for k in out if k.startswith("loss_")]
    out["loss_mean"] = float(np.mean([out[k] for k in present]))
    out["ppl_mean"] = float(np.mean(ppl))
    out["ppl_worst"] = float(np.max(ppl))
    out["loss_pooled"] = float(sums.sum() / max(counts.sum(), 1))
    return out


@torch.no_grad()
def rouge_l(model: Any, tok: Any, data: Tokenized, n: int, max_new_tokens: int, device: torch.device,
            amp: bool, seed: int) -> dict[str, float] | None:
    """Mean ROUGE-L F1 of greedy generations on `n` held-out prompts; None if rouge_score is missing."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return None
    from dfl.common.seeds import rng

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    pick = np.sort(rng(seed, "rouge_prompts").choice(len(data), size=min(n, len(data)), replace=False))
    model.eval()
    by_cat: dict[str, list[float]] = {}
    for i in pick:
        rec = data.records[i]
        ids = torch.tensor([tok(prompt_of(rec), add_special_tokens=False)["input_ids"]], device=device)
        with autocast(device, amp):
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        text = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True)
        f = scorer.score(rec["response"], text)["rougeL"].fmeasure
        by_cat.setdefault(rec["category"], []).append(f)
    allf = [f for v in by_cat.values() for f in v]
    out = {"rougeL": float(np.mean(allf))}
    out.update({f"rougeL_{c}": float(np.mean(v)) for c, v in by_cat.items()})
    return out

"""Server-side aggregation for federated LoRA. Pure tensor functions: no transformers, no PEFT.

A LoRA state is a dict {key: tensor} as `peft.get_peft_model_state_dict` returns it, with keys
`<module>.lora_A.weight` (A: r x in) and `<module>.lora_B.weight` (B: out x r). The adapted layer
computes W x + s * B A x with s = alpha / r. Flat vectors use sorted-key order.

Methods:
  naive  average A and B separately. (sum w B)(sum w A) != sum w B A, so the aggregate is not the
         average of the clients' updates; `naive` returns the relative Frobenius error of that gap.
  ffa    FFA-LoRA (Sun et al. 2024): A frozen at a shared seeded init, only B trained and averaged.
         sum w B_i A = (sum w B_i) A, so averaging is exact. It is also linear in the uploads, so it
         composes with SecAgg (sum of masked B) and distributed DP (noise on B) unchanged.
  flora  FLoRA (Wang et al. 2024): stack [w_1 s_1 B_1, ..., w_K s_K B_K] and [A_1; ...; A_K]; the
         product is exactly sum w_i s_i B_i A_i, for any mix of client ranks. The server merges it
         into the base weights and every client restarts from a fresh adapter next round.
  full   full fine-tuning FedAvg: a streaming fp32 weighted mean of the client models.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import torch

State = Mapping[str, torch.Tensor]

A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"


# ------------------------------------------------------------------ layout helpers
def lora_modules(state: Iterable[str]) -> list[str]:
    """Sorted module prefixes that carry both an A and a B matrix."""
    keys = set(state)
    mods = sorted(k[: -len(A_SUFFIX)] for k in keys if k.endswith(A_SUFFIX))
    missing = [m for m in mods if m + B_SUFFIX not in keys]
    if missing:
        raise KeyError(f"lora_A without lora_B for {missing[:3]}")
    return mods


def flatten(state: State, keys: Sequence[str] | None = None) -> torch.Tensor:
    """One fp32 vector over `keys` (default: all keys, sorted)."""
    keys = sorted(state) if keys is None else keys
    if not keys:
        return torch.empty(0)
    return torch.cat([state[k].detach().reshape(-1).to(torch.float32) for k in keys])


def unflatten(vec: torch.Tensor, like: State, keys: Sequence[str] | None = None) -> dict[str, torch.Tensor]:
    """Inverse of `flatten`, shapes and dtypes taken from `like`."""
    keys = sorted(like) if keys is None else keys
    out, off = {}, 0
    for k in keys:
        n = like[k].numel()
        out[k] = vec[off : off + n].view_as(like[k]).to(like[k].dtype)
        off += n
    if off != vec.numel():
        raise ValueError(f"vector has {vec.numel()} values, layout needs {off}")
    return out


def normalise(weights: Sequence[float]) -> list[float]:
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("aggregation weights must sum to a positive value")
    return [float(w) / total for w in weights]


def weighted_mean(states: Sequence[State], weights: Sequence[float], keys: Sequence[str] | None = None,
                  ) -> dict[str, torch.Tensor]:
    """sum_i w_i x_i / sum_i w_i per key, accumulated in fp32."""
    w = normalise(weights)
    keys = sorted(states[0]) if keys is None else keys
    out = {}
    for k in keys:
        acc = torch.zeros(states[0][k].shape, dtype=torch.float32, device=states[0][k].device)
        for wi, s in zip(w, states, strict=True):
            acc.add_(s[k].to(torch.float32), alpha=wi)
        out[k] = acc
    return out


# ------------------------------------------------------------------ the update each client means
def products(state: State, scale: float = 1.0) -> dict[str, torch.Tensor]:
    """{module: s * B A}: the weight change a LoRA state applies."""
    return {m: scale * state[m + B_SUFFIX].float() @ state[m + A_SUFFIX].float() for m in lora_modules(state)}


def ideal_delta(states: Sequence[State], weights: Sequence[float], scales: Sequence[float] | None = None,
                ) -> dict[str, torch.Tensor]:
    """sum_i w_i s_i B_i A_i per module, computed one product at a time (the reference)."""
    w = normalise(weights)
    scales = [1.0] * len(states) if scales is None else scales
    out: dict[str, torch.Tensor] = {}
    for m in lora_modules(states[0]):
        acc = None
        for wi, si, s in zip(w, scales, states, strict=True):
            p = (wi * si) * (s[m + B_SUFFIX].float() @ s[m + A_SUFFIX].float())
            acc = p if acc is None else acc.add_(p)
        out[m] = acc
    return out


# ------------------------------------------------------------------ naive
def naive(states: Sequence[State], weights: Sequence[float]) -> tuple[dict[str, torch.Tensor], float]:
    """Average A and B separately. Returns (mean state, aggregation error) with

        error = ||sum w B_i A_i - (sum w B)(sum w A)||_F / ||sum w B_i A_i||_F

    summed over all modules (squared norms added before the square root).
    """
    mean = weighted_mean(states, weights)
    return mean, aggregation_error(states, weights, mean)


def aggregation_error(states: Sequence[State], weights: Sequence[float], mean: State | None = None) -> float:
    mean = weighted_mean(states, weights) if mean is None else mean
    ideal = ideal_delta(states, weights)
    num = den = 0.0
    for m, d in ideal.items():
        got = mean[m + B_SUFFIX].float() @ mean[m + A_SUFFIX].float()
        num += float((d - got).pow(2).sum())
        den += float(d.pow(2).sum())
    return (num / den) ** 0.5 if den > 0 else 0.0


# ------------------------------------------------------------------ FFA-LoRA
def ffa(states: Sequence[State], weights: Sequence[float]) -> dict[str, torch.Tensor]:
    """Average B; A is shared and frozen, so it must be identical across clients."""
    mods = lora_modules(states[0])
    for m in mods:
        a0 = states[0][m + A_SUFFIX]
        if any(not torch.equal(s[m + A_SUFFIX], a0) for s in states[1:]):
            raise ValueError(f"FFA-LoRA: clients disagree on the frozen A of {m}")
    out = weighted_mean(states, weights, [m + B_SUFFIX for m in mods])
    out.update({m + A_SUFFIX: states[0][m + A_SUFFIX].float().clone() for m in mods})
    return out


def b_keys(state: Iterable[str]) -> list[str]:
    return [m + B_SUFFIX for m in lora_modules(state)]


# ------------------------------------------------------------------ FLoRA
def flora_stack(states: Sequence[State], weights: Sequence[float], scales: Sequence[float],
                ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{module: (B_cat, A_cat)} with B_cat = [w_1 s_1 B_1 ... w_K s_K B_K] (out x sum r_i) and
    A_cat = [A_1; ...; A_K] (sum r_i x in). Ranks may differ between clients."""
    w = normalise(weights)
    out = {}
    for m in lora_modules(states[0]):
        b = torch.cat([(wi * si) * s[m + B_SUFFIX].float() for wi, si, s in zip(w, scales, states, strict=True)],
                      dim=1)
        a = torch.cat([s[m + A_SUFFIX].float() for s in states], dim=0)
        out[m] = (b, a)
    return out


def flora(states: Sequence[State], weights: Sequence[float], scales: Sequence[float]) -> dict[str, torch.Tensor]:
    """{module: delta W} = B_cat A_cat = sum_i w_i s_i B_i A_i, to be added to the base weights."""
    return {m: b @ a for m, (b, a) in flora_stack(states, weights, scales).items()}


# ------------------------------------------------------------------ full fine-tuning
class StreamingMean:
    """Weighted mean of client models, one client at a time, in fp32.

    Accumulates sum w_i (theta_i - g) so that only one client model and one accumulator are alive;
    `result(g)` returns g + sum w_i (theta_i - g) / sum w_i.
    """

    def __init__(self) -> None:
        self.acc: dict[str, torch.Tensor] = {}
        self.total = 0.0

    def add(self, state: State, base: State, weight: float) -> None:
        for k, v in state.items():
            d = v.detach().to(torch.float32) - base[k].to(torch.float32)
            if k in self.acc:
                self.acc[k].add_(d, alpha=float(weight))
            else:
                self.acc[k] = d.mul_(float(weight))
        self.total += float(weight)

    def result(self, base: State) -> dict[str, torch.Tensor]:
        if self.total <= 0:
            raise ValueError("no client was added")
        return {k: base[k].to(torch.float32) + self.acc[k] / self.total for k in self.acc}


# ------------------------------------------------------------------ communication (analytic)
def round_bytes(method: str, shapes: Mapping[str, tuple[int, int]], ranks: Sequence[int], n_full: int,
                n_clients: int, bytes_per_param: float) -> dict[str, float]:
    """Bytes moved in one committed round with cohort ranks `ranks` (one entry per uploader).

    shapes: {module: (out, in)} of the adapted linear layers; n_full: trainable parameters of the
    full model (tied embeddings counted once). Returns bytes_up and bytes_down summed over the cohort,
    plus bytes_down_sync for FLoRA (the stack broadcast to all n_clients, which every client needs to
    keep its base model in sync; for the other methods it equals bytes_down).
      naive  each client downloads and uploads A and B
      ffa    B only; A is regenerated from the shared seed
      flora  up: own A_i, B_i; down: the whole stack sum_i r_i (in + out) per module
      full   the whole model both ways
    """
    k = len(ranks)
    per_rank = sum(i + o for o, i in shapes.values())     # parameters of A + B at rank 1
    per_rank_b = sum(o for o, _ in shapes.values())
    bpp = float(bytes_per_param)
    if method == "naive":
        up = down = sum(r * per_rank for r in ranks)
    elif method == "ffa":
        up = down = sum(r * per_rank_b for r in ranks)
    elif method == "flora":
        up = stack = sum(r * per_rank for r in ranks)
        down = k * stack
        return {"bytes_up": up * bpp, "bytes_down": down * bpp, "bytes_down_sync": n_clients * stack * bpp}
    elif method == "full":
        up = down = k * n_full
    elif method == "central":
        up = down = 0
    else:
        raise KeyError(f"unknown fedlora method {method!r}")
    return {"bytes_up": up * bpp, "bytes_down": down * bpp, "bytes_down_sync": down * bpp}

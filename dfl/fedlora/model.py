"""Model loading and LoRA adapter state handling (transformers + PEFT).

One PEFT model per run. Each client's adapter is swapped in and out with
get/set_peft_model_state_dict; FLoRA with heterogeneous ranks keeps one adapter per rank and
activates the client's. Adapters are fp32; the frozen base is bf16 on CUDA unless the method
writes into it (FLoRA merges, full fine-tuning), where it is fp32 and compute runs under bf16
autocast. Qwen2.5 checkpoints are stored in bf16, so both choices see the same weights.

    model: Qwen/Qwen2.5-0.5B | ... | random:tiny   (random:tiny: a 2-layer Qwen2 with random weights
                                                    and a word-level tokenizer, built offline for tests)
"""

from __future__ import annotations

import os
from typing import Any

import torch

from dfl.common.seeds import torch_gen
from dfl.fedlora.aggregate import A_SUFFIX, B_SUFFIX, lora_modules

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def hf_offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0") not in ("", "0", "false", "False")


def load_tokenizer(name: str) -> Any:
    if name == "random:tiny":
        return _tiny_tokenizer()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str, dtype: torch.dtype, device: torch.device, seed: int, vocab_size: int | None = None) -> Any:
    if name == "random:tiny":
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(seed)
        cfg = Qwen2Config(vocab_size=vocab_size or 512, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                          tie_word_embeddings=True, initializer_range=0.2)
        return Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa")
    return model.to(device)


def _tiny_tokenizer() -> Any:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from dfl.fedlora.data import CATEGORIES, SYNTH_WORDS

    words = ["<pad>", "<eos>", "<unk>", "###", "Instruction", "Context", "Response", ":", "#", *SYNTH_WORDS,
             *CATEGORIES]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(words))}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def enable_checkpointing(model: Any) -> None:
    """Non-reentrant activation checkpointing (renamed in transformers 5)."""
    kw = {"use_reentrant": False}
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=kw)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)


def adapter_name(rank: int) -> str:
    return f"r{rank}"


class LoraModel:
    """A PEFT model with one LoRA adapter per rank in use; states are fp32 dicts in PEFT's key format."""

    def __init__(self, base: Any, ranks: list[int], alpha_per_rank: dict[int, float], targets: list[str],
                 grad_ckpt: bool):
        from peft import LoraConfig, get_peft_model

        self.ranks = sorted(set(ranks))
        self.alpha = dict(alpha_per_rank)
        if grad_ckpt:
            enable_checkpointing(base)
        self.model = None
        for r in self.ranks:
            lc = LoraConfig(r=r, lora_alpha=self.alpha[r], target_modules=targets, lora_dropout=0.0, bias="none",
                            task_type="CAUSAL_LM")
            if self.model is None:
                self.model = get_peft_model(base, lc, adapter_name=adapter_name(r))
            else:
                self.model.add_adapter(adapter_name(r), lc)
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
        self.active: int | None = None

    def scale(self, rank: int) -> float:
        return float(self.alpha[rank]) / rank

    def get(self, rank: int) -> dict[str, torch.Tensor]:
        from peft import get_peft_model_state_dict

        sd = get_peft_model_state_dict(self.model, adapter_name=adapter_name(rank))
        return {k: v.detach().float().clone() for k, v in sd.items()}

    def set(self, rank: int, state: dict[str, torch.Tensor]) -> None:
        from peft import set_peft_model_state_dict

        res = set_peft_model_state_dict(self.model, state, adapter_name=adapter_name(rank))
        bad = [k for k in getattr(res, "unexpected_keys", []) if "lora_" in k]
        if bad:
            raise KeyError(f"adapter keys not in the model: {bad[:3]}")

    def activate(self, rank: int, train_a: bool = True) -> list[torch.nn.Parameter]:
        """Make `rank`'s adapter the one in the forward pass; return its trainable parameters."""
        name = adapter_name(rank)
        self.model.base_model.set_adapter(name)
        self.active = rank
        params = []
        for n, p in self.model.named_parameters():
            mine = "lora_" in n and f".{name}." in n and (train_a or ".lora_B." in n)
            p.requires_grad_(mine)
            if mine:
                params.append(p)
        return params

    def fresh(self, rank: int, seed: int, *keys: object) -> dict[str, torch.Tensor]:
        """A ~ N(0, 1/r^2) (PEFT's gaussian init) drawn from a seeded generator in sorted-key order; B = 0."""
        g = torch_gen(seed, "lora_A", rank, *keys)
        out = {}
        for k, v in sorted(self.get(rank).items()):
            if k.endswith(A_SUFFIX):
                out[k] = torch.randn(v.shape, generator=g) / rank
            elif k.endswith(B_SUFFIX):
                out[k] = torch.zeros(v.shape)
            else:
                out[k] = v.cpu()
        return out

    def shapes(self) -> dict[str, tuple[int, int]]:
        sd = self.get(self.ranks[0])
        return {m: (int(sd[m + B_SUFFIX].shape[0]), int(sd[m + A_SUFFIX].shape[1])) for m in lora_modules(sd)}

    @torch.no_grad()
    def merge_(self, deltas: dict[str, torch.Tensor]) -> None:
        """W += delta for each adapted module (FLoRA)."""
        for m, d in deltas.items():
            w = self.model.get_submodule(m).base_layer.weight
            w.add_(d.to(device=w.device, dtype=w.dtype))

    def base_param_count(self) -> int:
        return sum(p.numel() for n, p in self.model.named_parameters() if "lora_" not in n)


def lm_parts(model: Any) -> tuple[Any, Any]:
    """(decoder, lm_head) of a causal LM, through a PEFT wrapper if there is one."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.get_decoder(), base.get_output_embeddings()

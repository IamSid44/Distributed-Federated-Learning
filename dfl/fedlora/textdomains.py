"""Text domains for federated LoRA (E10): one domain per client, so the data is non-IID.

Each domain is streamed from the Hugging Face hub (datasets only, no FL framework), packed into
fixed-length token blocks with the model's tokenizer, and cached under DATA_ROOT/text/. Train and
held-out blocks come from disjoint parts of the corpus.

  domain        source (license)
  math          openai/gsm8k                 (MIT)
  code          google-research-datasets/mbpp (CC BY 4.0)
  medical       qiaojin/PubMedQA abstracts   (MIT)
  encyclopedia  Salesforce/wikitext-2        (CC BY-SA 3.0)
  dialogue      HuggingFaceH4/ultrachat_200k (MIT)
  news          fancyzhx/ag_news             (AG's corpus, academic use)
  synthetic:<k> offline token sequences (tests and smoke runs; no tokenizer, no download)

The Hugging Face cache is wherever HF_HOME points (as for dfl.fedlora.data); set HF_HUB_OFFLINE=1
on compute nodes after a login-node prefetch (`python -m dfl.fedlora.run_flat --prefetch ...`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import torch

from dfl.common.seeds import torch_gen
from dfl.data.datasets import DATA_ROOT

SYNTH_VOCAB = 512  # token ids below this exist in every tokenizer we use

Fmt = Callable[[dict], str]


def _dialogue(ex: dict) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in ex["messages"])


# name: (repo, config, train split, held-out split or None to carve it from the train stream, formatter)
DOMAINS: dict[str, tuple[str, str | None, str, str | None, Fmt]] = {
    "math": ("openai/gsm8k", "main", "train", "test", lambda e: f"Question: {e['question']}\nAnswer: {e['answer']}"),
    "code": ("google-research-datasets/mbpp", "full", "train", "test", lambda e: f"# {e['text']}\n{e['code']}"),
    "medical": ("qiaojin/PubMedQA", "pqa_artificial", "train", None, lambda e: " ".join(e["context"]["contexts"])),
    "encyclopedia": ("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "test", lambda e: e["text"]),
    "dialogue": ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "test_sft", _dialogue),
    "news": ("fancyzhx/ag_news", None, "train", "test", lambda e: e["text"]),
}


def _texts(repo: str, conf: str | None, split: str, fmt: Fmt, skip: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(repo, conf, split=split, streaming=True)
    for i, ex in enumerate(ds):
        if i < skip:
            continue
        t = fmt(ex).strip()
        if t:
            yield t


def _pack(texts: Iterator[str], tok, seq_len: int, n_blocks: int) -> tuple[torch.Tensor, int]:
    """Concatenate documents separated by EOS and cut into blocks. Returns (blocks, documents used)."""
    need = seq_len * n_blocks
    buf: list[int] = []
    docs = 0
    for t in texts:
        buf += tok(t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        docs += 1
        if len(buf) >= need:
            break
    if len(buf) < need:
        n_blocks = len(buf) // seq_len
    return torch.tensor(buf[: n_blocks * seq_len], dtype=torch.long).view(n_blocks, seq_len), docs


def cache_path(model: str, domain: str, seq_len: int, n_train: int, n_test: int) -> Path:
    slug = model.replace("/", "--")
    return DATA_ROOT / "text" / slug / f"{domain}_L{seq_len}_tr{n_train}_te{n_test}.pt"


def synthetic_domain(domain: str, seq_len: int, n_train: int, n_test: int) -> dict:
    """`synthetic:<k>`: each block follows t' = (a_k t + b_k) mod V from a random start, so a model can
    learn it and domains differ. Deterministic in (domain, sizes); nothing is cached or downloaded."""
    k = int(domain.split(":", 1)[1])
    a, b = 2 * k + 3, 7 * k + 1

    def blocks(n: int, split: str) -> torch.Tensor:
        g = torch_gen(0, "synthetic_text", domain, split)
        out = torch.empty(n, seq_len, dtype=torch.long)
        out[:, 0] = torch.randint(0, SYNTH_VOCAB, (n,), generator=g)
        for j in range(1, seq_len):
            out[:, j] = (a * out[:, j - 1] + b) % SYNTH_VOCAB
        return out

    return {"train": blocks(n_train, "train"), "test": blocks(n_test, "test"), "domain": domain, "source": "synthetic"}


def load_domain(model: str, domain: str, seq_len: int, n_train: int, n_test: int, tok=None) -> dict:
    """{'train': LongTensor[n_train, L], 'test': LongTensor[n_test, L]} for one domain, cached."""
    if domain.startswith("synthetic:"):
        return synthetic_domain(domain, seq_len, n_train, n_test)
    path = cache_path(model, domain, seq_len, n_train, n_test)
    if path.exists():
        return torch.load(path)
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model)
    repo, conf, tr, te, fmt = DOMAINS[domain]
    train, used = _pack(_texts(repo, conf, tr, fmt), tok, seq_len, n_train)
    held = _texts(repo, conf, te, fmt) if te else _texts(repo, conf, tr, fmt, skip=used)
    test, _ = _pack(held, tok, seq_len, n_test)
    out = {"train": train, "test": test, "domain": domain, "source": repo}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out

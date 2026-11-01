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
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import torch

from dfl.data.datasets import DATA_ROOT

HF_HOME = DATA_ROOT / "hf"
os.environ.setdefault("HF_HOME", str(HF_HOME))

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


def load_domain(model: str, domain: str, seq_len: int, n_train: int, n_test: int, tok=None) -> dict:
    """{'train': LongTensor[n_train, L], 'test': LongTensor[n_test, L]} for one domain, cached."""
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

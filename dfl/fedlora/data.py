"""Dolly-15k as a federated instruction-tuning task. A record's `category` is its domain.

    data: dolly       databricks/databricks-dolly-15k (one JSONL file from the HF Hub cache;
                      HF_HOME and HF_HUB_OFFLINE=1 are honoured, so compute nodes need no network)
    data: synthetic   small generated records over the same 8 categories (tests, CI)

Each example is prompt + response + EOS, truncated to max_len; the prompt tokens are masked out
of the labels. Examples whose prompt leaves no room for a response token are dropped. A fixed
number of examples per category is held out for evaluation; the rest is split across clients:
  iid           uniform
  dirichlet     category skew, per-category proportions ~ Dir(alpha)  (dfl.data.split)
  one_category  client i holds only the (i mod 8)-th category; a category's data is cut evenly among its clients
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from dfl.common.seeds import rng
from dfl.data.split import Split, make_split

DOLLY_REPO = "databricks/databricks-dolly-15k"
DOLLY_FILE = "databricks-dolly-15k.jsonl"
CATEGORIES = [
    "brainstorming", "classification", "closed_qa", "creative_writing",
    "general_qa", "information_extraction", "open_qa", "summarization",
]


def dolly_path() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(DOLLY_REPO, DOLLY_FILE, repo_type="dataset")


def load_records(source: str, seed: int = 0, n_synthetic: int = 400) -> list[dict[str, str]]:
    if source == "dolly":
        with open(dolly_path(), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if source == "synthetic":
        return synthetic_records(n_synthetic, seed)
    raise KeyError(f"unknown fedlora.data {source!r}")


SYNTH_WORDS = ("alpha beta gamma delta river mountain city book music data model green blue red fast slow "
               "small large first last north south answer question list name write tell why how what").split()


def synthetic_records(n: int, seed: int) -> list[dict[str, str]]:
    """The instruction names category c, whose answers use only its own slice of the vocabulary,
    so the categories are distinguishable and a model can learn them."""
    g = rng(seed, "synthetic_dolly")
    per = len(SYNTH_WORDS) // len(CATEGORIES)
    out = []
    for i in range(n):
        c = i % len(CATEGORIES)
        own = SYNTH_WORDS[c * per : (c + 1) * per]
        q = " ".join([CATEGORIES[c], *g.choice(SYNTH_WORDS, size=int(g.integers(2, 6)))])
        a = " ".join(g.choice(own, size=int(g.integers(4, 12))))
        ctx = " ".join(g.choice(SYNTH_WORDS, size=6)) if c in (2, 5, 7) else ""
        out.append({"instruction": q, "context": ctx, "response": a, "category": CATEGORIES[c]})
    return out


def prompt_of(rec: dict[str, str]) -> str:
    ctx = rec.get("context", "").strip()
    parts = [f"### Instruction:\n{rec['instruction'].strip()}\n\n"]
    if ctx:
        parts.append(f"### Context:\n{ctx}\n\n")
    parts.append("### Response:\n")
    return "".join(parts)


@dataclass
class Tokenized:
    """Token ids of every kept example, its prompt length and its category index."""

    ids: list[torch.Tensor]
    prompt_len: np.ndarray
    cat: np.ndarray
    records: list[dict[str, str]]

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, idx: np.ndarray) -> Tokenized:
        idx = np.asarray(idx, dtype=np.int64)
        return Tokenized([self.ids[i] for i in idx], self.prompt_len[idx], self.cat[idx],
                         [self.records[i] for i in idx])

    def n_tokens(self) -> int:
        return int(sum(len(x) for x in self.ids) - self.prompt_len.sum())


def tokenize(records: list[dict[str, str]], tok: Any, max_len: int) -> Tokenized:
    prompts = [prompt_of(r) for r in records]
    responses = [r["response"].strip() for r in records]
    p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    r_ids = tok(responses, add_special_tokens=False)["input_ids"]
    eos = tok.eos_token_id
    ids, plen, cat, kept = [], [], [], []
    for rec, p, r in zip(records, p_ids, r_ids, strict=True):
        if len(p) >= max_len - 1 or rec["category"] not in CATEGORIES:
            continue
        seq = (list(p) + list(r) + [eos])[:max_len]
        ids.append(torch.tensor(seq, dtype=torch.long))
        plen.append(len(p))
        cat.append(CATEGORIES.index(rec["category"]))
        kept.append(rec)
    return Tokenized(ids, np.array(plen, dtype=np.int64), np.array(cat, dtype=np.int64), kept)


def holdout(data: Tokenized, per_category: int, seed: int, max_train: int | None = None,
            key: str = "fedlora_holdout") -> tuple[Tokenized, Tokenized]:
    """(train, eval): `per_category` random examples of each category go to eval (`key` names the draw,
    so a validation split can be carved from the training part with a different key)."""
    g = rng(seed, key)
    ev = []
    for c in range(len(CATEGORIES)):
        ix = np.flatnonzero(data.cat == c)
        ev.append(g.choice(ix, size=min(per_category, len(ix) // 2), replace=False))
    ev_ix = np.sort(np.concatenate(ev))
    tr_ix = np.setdiff1d(np.arange(len(data)), ev_ix)
    if max_train is not None and max_train < len(tr_ix):
        tr_ix = np.sort(rng(seed, "fedlora_subsample").choice(tr_ix, size=max_train, replace=False))
    return data.subset(tr_ix), data.subset(ev_ix)


def one_category(cats: np.ndarray, n_clients: int, rng_: np.random.Generator) -> Split:
    present = np.unique(cats)
    n_cat = len(present)
    if n_clients < n_cat:
        raise ValueError(f"one_category needs at least {n_cat} clients")
    out: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * n_clients
    for j, c in enumerate(present):
        owners = list(range(j, n_clients, n_cat))
        idx = rng_.permutation(np.flatnonzero(cats == c))
        for k, part in zip(owners, np.array_split(idx, len(owners)), strict=True):
            out[k] = np.sort(part)
    return Split("one_category", {}, out)


def make_client_split(split_cfg: dict[str, Any], cats: np.ndarray, n_clients: int, seed: int) -> Split:
    g = rng(seed, "split")
    if split_cfg["kind"] == "one_category":
        return one_category(cats, n_clients, g)
    return make_split(split_cfg, cats, n_clients, g)

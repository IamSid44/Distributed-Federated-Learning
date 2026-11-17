"""E10 federated LoRA: exactness of the aggregation rules, analytic bytes, and a 2-round smoke run."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from dfl.fedlora import aggregate as agg

MODS = {"layers.0.q_proj": (12, 10), "layers.0.down_proj": (10, 24)}  # module: (out, in)


def lora_state(g: torch.Generator, rank: int, a: dict | None = None) -> dict[str, torch.Tensor]:
    s = {}
    for m, (o, i) in MODS.items():
        fresh = torch.randn(rank, i, generator=g, dtype=torch.float64)
        s[m + agg.A_SUFFIX] = a[m + agg.A_SUFFIX].clone() if a else fresh
        s[m + agg.B_SUFFIX] = torch.randn(o, rank, generator=g, dtype=torch.float64)
    return s


def to64(d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.double() for k, v in d.items()}


def test_ffa_is_exact_average_of_products():
    g = torch.Generator().manual_seed(0)
    shared = lora_state(g, 4)
    states = [lora_state(g, 4, a=shared) for _ in range(5)]
    w = [3.0, 1.0, 2.0, 5.0, 4.0]
    out = agg.ffa(states, w)
    ideal = agg.ideal_delta(states, w)
    for m in MODS:
        got = out[m + agg.B_SUFFIX].double() @ out[m + agg.A_SUFFIX].double()
        torch.testing.assert_close(got, ideal[m].double(), rtol=1e-5, atol=1e-6)
    assert agg.aggregation_error(states, w) < 1e-6  # same A: naive is exact too


def test_ffa_rejects_different_a():
    g = torch.Generator().manual_seed(1)
    with pytest.raises(ValueError):
        agg.ffa([lora_state(g, 4), lora_state(g, 4)], [1.0, 1.0])


@pytest.mark.parametrize("ranks", [[4, 4, 4], [4, 8, 16]])
def test_flora_stacking_is_exact(ranks):
    g = torch.Generator().manual_seed(2)
    states = [lora_state(g, r) for r in ranks]
    w = [1.0, 2.0, 3.0]
    scales = [32 / r for r in ranks]
    stack = agg.flora_stack(states, w, scales)
    delta = agg.flora(states, w, scales)
    ideal = agg.ideal_delta(states, w, scales)
    for m, (o, i) in MODS.items():
        b, a = stack[m]
        assert b.shape == (o, sum(ranks)) and a.shape == (sum(ranks), i)
        manual = sum(wi / sum(w) * si * (s[m + agg.B_SUFFIX] @ s[m + agg.A_SUFFIX])
                     for wi, si, s in zip(w, scales, states, strict=True))
        torch.testing.assert_close(delta[m].double(), manual, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(delta[m], ideal[m], rtol=1e-5, atol=1e-5)


def test_naive_error_positive_for_random_clients():
    g = torch.Generator().manual_seed(3)
    states = [lora_state(g, 8) for _ in range(4)]
    mean, err = agg.naive(states, [1.0] * 4)
    assert 0.05 < err < 10
    for m in MODS:  # A and B are each the plain mean
        torch.testing.assert_close(mean[m + agg.A_SUFFIX].double(),
                                   torch.stack([s[m + agg.A_SUFFIX] for s in states]).mean(0))
    # one client: nothing to mix, so no error
    assert agg.naive(states[:1], [1.0])[1] < 1e-6


def test_streaming_mean_matches_direct():
    g = torch.Generator().manual_seed(4)
    base = {"w": torch.randn(5, 3, generator=g), "b": torch.randn(3, generator=g)}
    clients = [{k: v + torch.randn(v.shape, generator=g) for k, v in base.items()} for _ in range(3)]
    w = [1.0, 3.0, 6.0]
    acc = agg.StreamingMean()
    for c, wi in zip(clients, w, strict=True):
        acc.add(c, base, wi)
    got = acc.result(base)
    want = agg.weighted_mean(clients, w)
    for k in base:
        torch.testing.assert_close(got[k], want[k], rtol=1e-5, atol=1e-6)


def test_flatten_roundtrip_sorted():
    g = torch.Generator().manual_seed(5)
    s = to64(lora_state(g, 4))
    v = agg.flatten(s)
    assert v.numel() == sum(t.numel() for t in s.values())
    back = agg.unflatten(v, s)
    assert list(back) == sorted(s)
    for k in s:
        torch.testing.assert_close(back[k], s[k], rtol=1e-6, atol=1e-6)


def test_round_bytes():
    per_rank = sum(o + i for o, i in MODS.values())
    per_rank_b = sum(o for o, _ in MODS.values())
    n = agg.round_bytes("naive", MODS, [16, 16], 1000, 24, 2)
    assert n["bytes_up"] == n["bytes_down"] == 2 * 16 * per_rank * 2
    f = agg.round_bytes("ffa", MODS, [16, 16], 1000, 24, 2)
    assert f["bytes_up"] == 2 * 16 * per_rank_b * 2 and f["bytes_up"] < n["bytes_up"]
    fl = agg.round_bytes("flora", MODS, [4, 8, 16], 1000, 24, 2)
    assert fl["bytes_up"] == 28 * per_rank * 2
    assert fl["bytes_down"] == 3 * fl["bytes_up"] and fl["bytes_down_sync"] == 24 * fl["bytes_up"]
    full = agg.round_bytes("full", MODS, [0, 0], 1000, 24, 2)
    assert full["bytes_up"] == full["bytes_down"] == 2 * 1000 * 2


# ------------------------------------------------------------------ end to end, tiny random model, CPU
HAVE_HF = all(importlib.util.find_spec(m) is not None for m in ("transformers", "peft", "tokenizers"))


@pytest.mark.skipif(not HAVE_HF, reason="needs the llm extra (transformers, peft)")
@pytest.mark.parametrize("method", ["naive", "ffa", "flora", "full", "central"])
def test_smoke_two_rounds(method):
    from dfl.config import load_config
    from dfl.fedlora import run as fr

    ov = ["name=e10_test", "device=cpu", "rounds=2", "clients.n=8", "round.cohort_size=3",
          "round.min_participants=2", "round.deadline.fixed_s=1.0e9", "split.kind=one_category",
          "fedlora.model=random:tiny", "fedlora.data=synthetic", "fedlora.n_synthetic=240", "fedlora.max_len=64",
          "fedlora.eval_per_category=4", "fedlora.local_steps=3", "fedlora.batch_size=4", "fedlora.eval_every=1",
          "fedlora.rank=4", "fedlora.alpha=8", "fedlora.rouge_n=0", "fedlora.lr=0.01"]
    ov.append("fedlora.centralized=true" if method == "central" else f"fedlora.method={method}")
    if method == "flora":
        ov.append("fedlora.flora_ranks=[2,4]")
    cfg = fr.resolve(load_config(None, ov))
    fed = fr.FedLoRA(cfg)
    rows = []
    fed.run(rows.append)
    assert fed.committed == 2
    init, last = rows[0], rows[-1]
    assert init["outcome"] == "init" and last["outcome"] == "commit"
    assert last["ppl_mean"] < init["ppl_mean"]  # two rounds at a high lr do learn the synthetic task
    if method == "naive":
        assert all(r["agg_error"] > 0 for r in rows[1:])
    if method == "central":
        assert last["cum_bytes"] == 0
    else:
        assert last["cum_bytes"] > 0
    # same config, same seed: same model
    fed2 = fr.FedLoRA(cfg)
    fed2.run()
    assert fed2.final_hash() == fed.final_hash()


@pytest.mark.skipif(not HAVE_HF, reason="needs the llm extra (transformers, peft)")
def test_ffa_keeps_a_frozen_and_flora_merges():
    from dfl.config import load_config
    from dfl.fedlora import run as fr

    ov = ["device=cpu", "rounds=1", "clients.n=8", "round.cohort_size=2", "round.min_participants=2",
          "round.deadline.fixed_s=1.0e9", "fedlora.model=random:tiny", "fedlora.data=synthetic",
          "fedlora.n_synthetic=160", "fedlora.max_len=64", "fedlora.eval_per_category=4", "fedlora.local_steps=2",
          "fedlora.batch_size=4", "fedlora.rank=4", "fedlora.alpha=8", "fedlora.rouge_n=0"]
    ffa = fr.FedLoRA(fr.resolve(load_config(None, [*ov, "fedlora.method=ffa"])))
    a0 = {k: v.clone() for k, v in ffa.global_adapter.items() if k.endswith(agg.A_SUFFIX)}
    ffa.run_round()
    for k, v in a0.items():
        assert torch.equal(ffa.global_adapter[k].cpu(), v.cpu())
    fl = fr.FedLoRA(fr.resolve(load_config(None, [*ov, "fedlora.method=flora"])))
    m = sorted(fl.shapes)[0]
    w0 = fl.model.get_submodule(m).base_layer.weight.detach().clone()
    fl.run_round()
    assert not torch.equal(fl.model.get_submodule(m).base_layer.weight, w0)

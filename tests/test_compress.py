"""Update compression (E13): operators, byte accounting, error feedback, FL emulation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dfl.config import load_config
from dfl.data.datasets import TensorDataset
from dfl.emulation import sync
from dfl.gossip.run import load_compressor
from dfl.plugins.compress import Compressor, build_compressor


def _vec(d: int = 2000, seed: int = 0) -> torch.Tensor:
    return torch.randn(d, generator=torch.Generator().manual_seed(seed))


def _mk(kind: str, **kw) -> Compressor:
    return build_compressor({"kind": kind, "k_frac": 0.1, "bits": 4, "error_feedback": False, **kw})


def test_identity_is_exact():
    c = build_compressor({"kind": "none"})
    v = _vec()
    out, nbytes = c(v, {})
    assert out is v and nbytes == 4 * v.numel() and c.wire_bytes(7) == 28


def test_build_accepts_a_whole_config():
    cfg = load_config(None, ["compress.kind=topk", "compress.k_frac=0.05", "seed=3"])
    c = build_compressor(cfg)
    assert (c.kind, c.k_frac, c.seed) == ("topk", 0.05, 3)
    assert load_compressor(cfg) is not None and load_compressor(load_config(None)) is None


def test_validate_forbids_secagg():
    with pytest.raises(ValueError, match="secagg"):
        load_config(None, ["compress.kind=topk", "secagg.enabled=true"])


def test_topk_keeps_the_largest_magnitudes():
    v = _vec(500)
    out, _ = _mk("topk", k_frac=0.1)(v, {})
    k = 50
    kept = out.nonzero().flatten()
    assert len(kept) == k
    assert torch.equal(out[kept], v[kept])  # surviving values are exact
    thresh = v.abs().topk(k).values.min()
    assert (v[kept].abs() >= thresh).all() and (v.abs() > thresh).sum() <= k
    assert (out == 0).sum() == len(v) - k


def test_randk_is_seeded_and_unbiased():
    v = _vec(200)
    c = _mk("randk", k_frac=0.1)
    a, _ = c(v, {"seed": 7})
    b, _ = c(v, {"seed": 7})
    assert torch.equal(a, b) and (a != 0).sum() == 20
    state = {"seed": 1}
    mean = torch.stack([c(v, state)[0] for _ in range(6000)]).mean(0)
    assert (mean - v).norm() / v.norm() < 0.1
    nz = a[a != 0]
    assert torch.allclose(nz, v[a != 0] * 10)  # d / k scaling


def test_qsgd_is_unbiased_and_levels_are_quantized():
    v = _vec(1000)
    c = _mk("qsgd", bits=4)
    state = {"seed": 5}
    outs = torch.stack([c(v, state)[0] for _ in range(1500)])
    assert (outs.mean(0) - v).norm() / v.norm() < 0.06  # per-sample error ~ sqrt(omega) ~ 1.2, /sqrt(1500)
    # every output coordinate is norm * level / s for an integer level
    b, s = c.bucket, c.levels
    x = torch.nn.functional.pad(outs[0], (0, (-1000) % b)).view(-1, b)
    norms = torch.nn.functional.pad(v, (0, (-1000) % b)).view(-1, b).norm(dim=1, keepdim=True)
    lv = x.abs() / norms * s
    assert torch.allclose(lv, lv.round(), atol=1e-4) and lv.max() <= s + 1e-4


def test_qsgd_more_bits_is_more_accurate():
    v = _vec(1000)
    errs = [(_mk("qsgd", bits=b)(v, {"seed": 0})[0] - v).norm().item() for b in (2, 4, 8)]
    assert errs[0] > errs[1] > errs[2]


def test_q8_is_unbiased_bytes_and_levels():
    # ported from the deploy-mode branch's Compressor(kind=q8): max-abs scale, stochastic rounding, d + 4 bytes
    x = torch.linspace(-1, 1, 50)
    c = _mk("q8")
    state = {"seed": 0}
    outs = torch.stack([c(x, state)[0] for _ in range(3000)])
    assert float((outs.mean(0) - x).abs().max()) < 0.01  # one step is 1/127; the bias is zero
    lv = outs[0] * 127.0  # max|x| = 1: every coordinate is an integer level in -127..127
    assert torch.allclose(lv, lv.round(), atol=1e-4) and lv.abs().max() <= 127
    assert float((outs - x).abs().max()) <= 1 / 127 + 1e-6  # never more than one level away
    assert c(torch.randn(10_000), {})[1] == 10_004 == c.wire_bytes(10_000)
    assert torch.equal(c(x, {"seed": 3})[0], c(x, {"seed": 3})[0])
    assert c(torch.zeros(5), {})[0].abs().sum() == 0  # all-zero input stays exact


def test_sign_is_scaled_sign():
    v = torch.tensor([3.0, -1.0, 0.0, -2.0])
    out, nbytes = _mk("sign")(v, {})
    assert torch.equal(out, torch.tensor([1.5, -1.5, 1.5, -1.5])) and nbytes == 4 + 1


@pytest.mark.parametrize("d", [100, 1000, 100_000, 190_000])
def test_byte_counts_are_exact(d):
    v = torch.zeros(d)
    k = max(1, round(0.01 * d))
    topk, randk = _mk("topk", k_frac=0.01), _mk("randk", k_frac=0.01)
    assert topk(v, {})[1] == 4 * k + min(4 * k, math.ceil(d / 8)) == topk.wire_bytes(d)
    assert randk(v, {})[1] == 4 * k + 8
    for bits in (2, 4, 8):
        q = _mk("qsgd", bits=bits)
        assert q(v, {})[1] == 4 * math.ceil(d / 512) + math.ceil(d * (bits + 1) / 8)
    assert _mk("sign")(v, {})[1] == 4 + math.ceil(d / 8)
    assert _mk("q8")(v, {})[1] == d + 4
    assert topk.ratio(d) > 1


def test_topk_picks_bitmask_when_cheaper():
    c = _mk("topk", k_frac=0.5)
    d = 800
    assert c.wire_bytes(d) == 4 * 400 + 100  # mask d/8 = 100 B beats 1600 B of int32 indices
    c = _mk("topk", k_frac=0.001)
    assert c.wire_bytes(100_000) == 4 * 100 + 400


@pytest.mark.parametrize("kind,kw", [("topk", {"k_frac": 0.05}), ("randk", {"k_frac": 0.2}), ("sign", {}),
                                     ("qsgd", {"bits": 2}), ("q8", {})])
def test_error_feedback_transmits_everything_eventually(kind, kw):
    d, T = 300, 400
    c = _mk(kind, error_feedback=True, **kw)
    g = torch.Generator().manual_seed(3)
    state = {"seed": 11}
    total_in = torch.zeros(d)
    total_out = torch.zeros(d)
    for _ in range(T):
        x = torch.randn(d, generator=g)
        out, _ = c(x, state)
        total_in += x
        total_out += out
    # sent + residual == input exactly; the residual stays bounded
    assert torch.allclose(total_out + state["residual"], total_in, atol=1e-3)
    assert state["residual"].norm() < 0.2 * total_in.norm() + 40


def test_without_error_feedback_there_is_no_memory():
    state: dict = {}
    _mk("topk")(_vec(100), state)
    assert "residual" not in state


def test_ef_randk_is_unscaled_and_contractive():
    c = _mk("randk", error_feedback=True)
    assert not c.rescale
    v = torch.ones(100)
    out, _ = c(v, {"seed": 0})
    assert out.max() == 1.0
    assert _mk("randk", error_feedback=True, rescale=True).rescale
    assert _mk("qsgd", error_feedback=True).rescale is False and _mk("qsgd").rescale is True


def test_works_on_cuda_if_available():
    if not torch.cuda.is_available():
        pytest.skip("no cuda")
    v = _vec(1000).cuda()
    for kind in ("topk", "randk", "qsgd", "q8", "sign"):
        out, _ = _mk(kind)(v, {"seed": 0})
        assert out.device == v.device


def test_choco_gossip_converges_with_topk():
    from dfl.gossip import topology as T
    from dfl.gossip.dpsgd import choco_mix

    n, d = 8, 50
    W = T.mixing(T.build("ring", n))
    X = torch.randn(n, d, generator=torch.Generator().manual_seed(0))
    X = X.clone()
    target = X.mean(0)
    X_hat = torch.zeros_like(X)
    c = _mk("topk", k_frac=0.2)
    states = [{} for _ in range(n)]
    for _ in range(600):
        X, _ = choco_mix(X, X_hat, torch.as_tensor(W, dtype=X.dtype), range(n), c, states, 0.2)
    assert (X - target).abs().max() < 1e-2


# ---------------------------------------------------------------- FL emulation
def _synthetic(name: str = "mnist") -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 1, 28, 28, generator=g)
    ytr, yte = torch.randint(0, 10, (400,), generator=g), torch.randint(0, 10, (100,), generator=g)
    xtr = centers[ytr] + 0.8 * torch.randn(400, 1, 28, 28, generator=g)
    xte = centers[yte] + 0.8 * torch.randn(100, 1, 28, 28, generator=g)
    return TensorDataset(name, xtr, ytr, xte, yte, 10)


def _fed(monkeypatch, *overrides: str) -> tuple[sync.Federation, list[dict]]:
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    base = ["device=cpu", "clients.n=4", "rounds=2", "round.min_participants=4", "round.cohort_size=null",
            "split.kind=iid", "train.model=small_cnn", "train.batch_size=16", "train.lr=0.05",
            "train.local_epochs=1", "eval.every=1"]
    fed = sync.Federation(load_config(None, base + list(overrides)))
    rows: list[dict] = []
    fed.run(rows.append)
    return fed, rows


def test_emulation_topk_two_rounds(monkeypatch):
    fed, rows = _fed(monkeypatch, "compress.kind=topk", "compress.k_frac=0.01")
    d = fed.n_params
    wire = fed.uplink.wire_bytes(d)
    assert wire < 0.05 * fed.model_bytes
    assert [r["bytes_up_compressed"] for r in rows] == [4 * wire] * 2
    assert rows[1]["cum_bytes_up_compressed"] == 8 * wire
    assert rows[1]["cum_bytes_compressed"] == 2 * (4 * fed.model_bytes + 4 * wire)  # downlink stays dense
    assert rows[0]["bytes_up"] == 4 * fed.model_bytes  # the dense counters are unchanged
    # error feedback state persists per client
    assert set(fed.comp_state) == {f"c{i:03d}" for i in range(4)}
    assert all(s["residual"].abs().sum() > 0 for s in fed.comp_state.values())
    assert np.isfinite(rows[-1]["test_loss"]) and rows[-1]["committed_round"] == 2


def test_emulation_without_compression_has_no_compressed_columns(monkeypatch):
    fed, rows = _fed(monkeypatch)
    assert fed.uplink is None and "bytes_up_compressed" not in rows[0]


def test_compression_off_equals_kind_none(monkeypatch):
    _, a = _fed(monkeypatch)
    _, b = _fed(monkeypatch, "compress.kind=none", "compress.error_feedback=false")
    assert [r["model_sha256"] for r in a] == [r["model_sha256"] for r in b]


def test_emulation_compressed_run_is_deterministic(monkeypatch):
    _, a = _fed(monkeypatch, "compress.kind=randk", "compress.k_frac=0.05")
    _, b = _fed(monkeypatch, "compress.kind=randk", "compress.k_frac=0.05")
    assert [r["model_sha256"] for r in a] == [r["model_sha256"] for r in b]


def test_emulation_rejects_grouped_aggregation(monkeypatch):
    with pytest.raises(ValueError, match="compress"):
        _fed(monkeypatch, "compress.kind=topk", "aggregation.group_size=2")


def test_gossip_with_topk_sends_fewer_bytes(monkeypatch):
    from dfl.gossip.dpsgd import Gossip

    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    base = ["device=cpu", "clients.n=6", "round.min_participants=1", "split.kind=iid", "train.model=small_cnn",
            "train.batch_size=16", "train.lr=0.05", "eval.every=4", "gossip.steps=4", "gossip.local_steps=1",
            "gossip.topology=ring"]
    out = {}
    for name, extra in [("dense", []), ("topk", ["compress.kind=topk", "compress.k_frac=0.05",
                                                  "compress.error_feedback=false", "gossip.compress_gamma=0.3"])]:
        cfg = load_config(None, base + extra)
        g = Gossip(cfg)
        g.compressor = load_compressor(cfg)
        rows: list[dict] = []
        g.run(rows.append)
        out[name] = rows[-1]["bytes_per_node"]
    assert out["topk"] < 0.15 * out["dense"]


def test_init_model_path_sets_the_start_model(monkeypatch, tmp_path):
    # init.model_path (emulation start model, shared with the coordinator and the demo); lives here for _fed
    from dfl.common.serialize import vector_to_bytes

    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    base = ["device=cpu", "clients.n=4", "split.kind=iid", "train.model=small_cnn", "round.min_participants=4"]
    fresh = sync.Federation(load_config(None, base))
    start = torch.randn(fresh.n_params, generator=torch.Generator().manual_seed(9))
    p = tmp_path / "start.safetensors"
    p.write_bytes(vector_to_bytes(start))
    fed = sync.Federation(load_config(None, [*base, f"init.model_path={p.as_posix()}"]))
    assert torch.equal(fed.global_model, start) and not torch.equal(fresh.global_model, start)
    p.write_bytes(vector_to_bytes(start[:10]))
    with pytest.raises(ValueError, match="init.model_path"):
        sync.Federation(load_config(None, [*base, f"init.model_path={p.as_posix()}"]))


def test_emulation_honours_attack_clients(monkeypatch):
    # attack.clients picks the attackers explicitly (shared with the deployment via malicious_indices)
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    base = ["device=cpu", "clients.n=6", "split.kind=iid", "train.model=small_cnn", "round.min_participants=6",
            "attack.name=sign_flip"]
    fed = sync.Federation(load_config(None, [*base, "attack.clients=[1, 4]"]))
    assert fed.malicious == {"c001", "c004"} and fed.attack is not None
    from dfl.common.seeds import rng

    fed = sync.Federation(load_config(None, [*base, "attack.fraction=0.5"]))
    expect = {f"c{int(i):03d}" for i in rng(0, "malicious").choice(6, size=3, replace=False)}
    assert fed.malicious == expect

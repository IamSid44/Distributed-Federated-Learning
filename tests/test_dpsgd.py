"""D-PSGD / AD-PSGD (E14): consensus on toy problems and the emulator end to end."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dfl.config import load_config
from dfl.data.datasets import TensorDataset
from dfl.emulation import sync
from dfl.gossip import topology as T
from dfl.gossip.dpsgd import Gossip, choco_mix, identity_compressor


def _w(kind: str, n: int) -> torch.Tensor:
    return torch.as_tensor(T.mixing(T.build(kind, n, degree=4, seed=0)), dtype=torch.float64)


def _dpsgd_quadratic(kind: str, steps: int, n: int = 16, d: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Node i minimizes f_i(x) = ||x - b_i||^2 / 2; the global optimum is mean(b)."""
    g = torch.Generator().manual_seed(0)
    b = torch.randn(n, d, generator=g, dtype=torch.float64) * 3
    x = torch.zeros(n, d, dtype=torch.float64)
    w = _w(kind, n)
    for t in range(steps):
        lr = 0.5 / (1 + t / 20)
        x = x - lr * (x - b)   # local gradient step
        x = w @ x              # gossip
    return x, b


def _consensus(x: torch.Tensor) -> float:
    return float(((x - x.mean(0)) ** 2).sum(1).mean())


@pytest.mark.parametrize("kind", T.KINDS)
def test_dpsgd_quadratic_reaches_consensus_at_the_optimum(kind):
    x, b = _dpsgd_quadratic(kind, 3000)
    assert torch.allclose(x.mean(0), b.mean(0), atol=1e-8)  # W doubly stochastic: x_bar follows exact GD
    # with a decaying step the disagreement shrinks like lr^2 / gap^2: 100x less lr^2, >= 20x less disagreement
    early = _consensus(_dpsgd_quadratic(kind, 300)[0])
    assert _consensus(x) < 0.05 and _consensus(x) <= max(early / 20, 1e-20)
    assert torch.allclose(x, b.mean(0).expand_as(x), atol=0.5)


def test_better_connected_graphs_agree_sooner():
    cons = {k: _consensus(_dpsgd_quadratic(k, 200)[0]) for k in ("ring", "exponential", "complete")}
    assert cons["complete"] < cons["exponential"] < cons["ring"]


def test_choco_with_identity_is_exact_mixing():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, 6, generator=g, dtype=torch.float64)
    w = _w("ring", 8)
    x_hat = x.clone()
    out, nbytes = choco_mix(x, x_hat, w, range(8), identity_compressor, [{} for _ in range(8)], 1.0)
    assert torch.allclose(out, w @ x) and nbytes == 6 * 4


def test_choco_with_topk_reaches_average():
    def topk(vec, state):
        k = max(1, vec.numel() // 2)
        idx = vec.abs().topk(k).indices
        out = torch.zeros_like(vec)
        out[idx] = vec[idx]
        return out, k * 8

    g = torch.Generator().manual_seed(2)
    x = torch.randn(10, 8, generator=g, dtype=torch.float64)
    target = x.mean(0)
    w = _w("exponential", 10)
    x_hat = torch.zeros_like(x)
    states = [{} for _ in range(10)]
    for _ in range(400):
        x, _ = choco_mix(x, x_hat, w, range(10), topk, states, 0.4)
    assert torch.allclose(x.mean(0), target, atol=1e-10)  # the average is invariant
    assert _consensus(x) < 1e-8


# ---------------------------------------------------------------------- emulator end to end
def _synthetic(name: str = "mnist") -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 1, 28, 28, generator=g)
    ytr, yte = torch.randint(0, 10, (800,), generator=g), torch.randint(0, 10, (200,), generator=g)
    xtr = centers[ytr] + 0.8 * torch.randn(800, 1, 28, 28, generator=g)
    xte = centers[yte] + 0.8 * torch.randn(200, 1, 28, 28, generator=g)
    return TensorDataset(name, xtr, ytr, xte, yte, 10)


def _gossip(monkeypatch, *overrides: str) -> tuple[Gossip, list[dict]]:
    monkeypatch.setattr(sync, "load_dataset", _synthetic)
    base = ["device=cpu", "clients.n=8", "round.min_participants=1", "split.kind=iid", "train.model=small_cnn",
            "train.batch_size=16", "train.lr=0.05", "eval.every=4", "gossip.steps=8", "gossip.local_steps=2"]
    g = Gossip(load_config(None, base + list(overrides)))
    rows: list[dict] = []
    g.run(rows.append)
    return g, rows


def test_sync_gossip_learns_and_counts_messages(monkeypatch):
    g, rows = _gossip(monkeypatch, "gossip.topology=ring")
    assert [r["step"] for r in rows] == list(range(1, 9))
    assert rows[-1]["msgs_per_node"] == 2 * 8  # ring: two neighbours per step
    assert rows[-1]["bytes_per_node"] == 2 * 8 * g.model_bytes
    assert rows[-1]["spectral_gap"] == pytest.approx(T.spectral_gap(T.mixing(T.build("ring", 8))))
    evals = [r for r in rows if "test_acc" in r]
    assert len(evals) == 2 and evals[-1]["test_acc"] > 0.5
    assert all(r["consensus"] >= 0 and np.isfinite(r["consensus"]) for r in rows)


def test_complete_graph_is_exact_averaging(monkeypatch):
    g, rows = _gossip(monkeypatch, "gossip.topology=complete")
    assert all(r["consensus"] < 1e-9 for r in rows)  # W = 11^T / n: every node holds the mean


def test_async_adpsgd(monkeypatch):
    g, rows = _gossip(monkeypatch, "gossip.topology=exponential", "gossip.mode=async")
    assert len(rows) == 8
    assert rows[-1]["sim_clock_s"] > rows[0]["sim_clock_s"] > 0
    # each exchange is one message from each side: ~ one per node per step
    assert rows[-1]["msgs_per_node"] == pytest.approx(2 * 8, rel=0.25)
    assert [r for r in rows if "test_acc" in r][-1]["test_acc"] > 0.4


def test_churn_leave_detect_and_rejoin(monkeypatch):
    ev = '[{step: 2, leave: [1, 2]}, {step: 5, join: [1]}]'
    g, rows = _gossip(monkeypatch, "gossip.topology=ring", f"gossip.churn.events={ev}", "gossip.detect_steps=2")
    alive = [r["alive"] for r in rows]
    assert alive == [8, 8, 6, 6, 6, 7, 7, 7]
    assert rows[-1]["leaves"] == 2 and rows[-1]["joins"] == 1
    assert g.alive.tolist() == [True, True, False, True, True, True, True, True]
    # after detection the topology is rebuilt over the survivors: still a connected ring
    assert T.connected(g.adj, g.alive) and (g.adj.sum(1)[g.alive] == 2).all()
    assert rows[1]["spectral_gap"] != rows[-1]["spectral_gap"]


def test_stale_mix_keeps_the_departed_model_in_the_average(monkeypatch):
    # node 1 leaves at step 2 and is never detected: with stale_mix its frozen model stays in its
    # neighbours' averages; without, the exchange times out and the weight stays on the sender
    ev = '[{step: 2, leave: [1]}]'
    common = ["gossip.topology=ring", f"gossip.churn.events={ev}", "gossip.detect_steps=1000"]
    stale, rs = _gossip(monkeypatch, *common, "gossip.stale_mix=true")
    drop, rd = _gossip(monkeypatch, *common)
    w = stale.W.cpu().numpy()
    assert w[1, 1] == 1.0 and w[1].sum() == 1.0  # the departed row is frozen
    assert w[0, 1] > 0 and w[2, 1] > 0  # its neighbours still pull its last model
    assert drop.W.cpu().numpy()[0, 1] == 0.0
    assert [r["alive"] for r in rs] == [r["alive"] for r in rd] == [8, 8, 7, 7, 7, 7, 7, 7]
    assert rs[-1]["consensus"] != rd[-1]["consensus"]


def test_batched_matches_sequential(monkeypatch):
    seq, rs = _gossip(monkeypatch, "gossip.topology=torus")
    bat, rb = _gossip(monkeypatch, "gossip.topology=torus", "emulation.batched=true")
    assert bat.batched is not None
    # vmapped kernels reduce in another order; 16 compounded SGD steps stay within 1e-3
    assert torch.allclose(seq.X, bat.X, rtol=1e-3, atol=1e-3)

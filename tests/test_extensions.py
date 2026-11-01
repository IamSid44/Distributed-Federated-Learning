import asyncio
import math

import numpy as np
import pytest
import torch

from dfl.chaos.engine import compile_scenario
from dfl.chaos.netproxy import Network
from dfl.config import load_config
from dfl.gossip import graphs
from dfl.gossip.swim import Swim
from dfl.plugins.compression import Compressor
from dfl.workloads import expected_weight, staleness_scale


# ---------------------------------------------------------------- compression (WS7)
@pytest.mark.parametrize("kind", ["q8", "qsgd"])
def test_quantizers_are_unbiased(kind):
    # A short vector and many draws: QSGD's step is ||x|| / levels, so the test must average out
    # a large variance to see the (zero) bias.
    c = Compressor({"kind": kind, "levels": 4})
    x = torch.linspace(-1, 1, 50)
    avg = torch.stack([c.compress(x, "c0", 0, r)[0] for r in range(3000)]).mean(0)
    assert float((avg - x).abs().max()) < 0.08


def test_compressed_sizes():
    x = torch.randn(10_000)
    assert Compressor({"kind": "q8"}).compress(x, "c", 0, 0)[1] == 10_004
    assert Compressor({"kind": "qsgd", "levels": 16}).compress(x, "c", 0, 0)[1] == math.ceil(10_000 * 6 / 8) + 4
    assert Compressor({"kind": "topk", "frac": 0.01}).compress(x, "c", 0, 0)[1] == 8 * 100


def test_topk_error_feedback_loses_nothing_for_good():
    c = Compressor({"kind": "topk", "frac": 0.1, "error_feedback": True})
    x = torch.randn(1000)
    sent = sum(c.compress(x, "c0", 0, r)[0] for r in range(50))
    # everything sent plus what is still held back equals everything produced
    assert torch.allclose(sent + c.residual["c0"], 50 * x, atol=1e-3)


# ---------------------------------------------------------------- gossip graphs (WS6)
@pytest.mark.parametrize("kind", ["ring", "torus", "random_regular", "complete"])
def test_metropolis_is_doubly_stochastic(kind):
    a = graphs.build(kind, 16, np.random.default_rng(0), 4)
    w = graphs.metropolis(a)
    assert np.allclose(w, w.T) and np.allclose(w.sum(0), 1) and np.allclose(w.sum(1), 1)
    assert graphs.connected(a)


def test_spectral_gap_orders_topologies():
    gaps = {k: graphs.spectral_gap(graphs.metropolis(graphs.build(k, 16, np.random.default_rng(0), 4)))
            for k in ("ring", "torus", "complete")}
    assert gaps["ring"] < gaps["torus"] < gaps["complete"]


def test_swim_detects_crashes_without_false_positives():
    s = Swim(16, np.random.default_rng(1))
    s.run_until(10)
    s.crash(5)
    s.run_until(40)
    assert 5 in s.first_detect and s.first_detect[5] - s.crash_time[5] < 15
    assert 5 in s.all_detect and not s.false_positives
    assert all(5 not in s.believed_alive(i) for i in range(16) if i != 5)


# ---------------------------------------------------------------- chaos engine (WS0)
def test_scenario_compiles_exact_faults_into_the_config():
    sc = {"overrides": ["rounds=9"], "steps": [
        {"at": {"round": 3, "phase": "after_aggregated"}, "do": {"kill": "coordinator-leader"}},
        {"at": {"round": 4}, "do": {"byzantine": {"clients": [1, 2], "attack": "backdoor"}}},
        {"at": {"round": 5}, "do": {"netem": {"client": 0, "delay_ms": 100}}}]}
    overrides, runtime = compile_scenario(sc)
    assert any("after_aggregated" in o for o in overrides) and any("backdoor" in o for o in overrides)
    assert len(runtime) == 1 and "netem" in runtime[0]["do"]


def test_fault_proxy_delays_and_partitions():
    async def scenario():
        async def echo(r, w):
            while data := await r.read(100):
                w.write(data)
                await w.drain()
        server = await asyncio.start_server(echo, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        net = Network()
        link = await net.add("a->b", 0, f"127.0.0.1:{port}")
        link.listen = ("127.0.0.1", link._server.sockets[0].getsockname()[1])
        r, w = await asyncio.open_connection(*link.listen)
        loop = asyncio.get_running_loop()
        link.set(delay_ms=150)
        t0 = loop.time()
        w.write(b"ping")
        await w.drain()
        assert await r.read(4) == b"ping"
        took = loop.time() - t0
        link.set(down=True)  # partition: the connection is reset
        with pytest.raises((ConnectionError, OSError, asyncio.IncompleteReadError)):
            w.write(b"x")
            await w.drain()
            data = await asyncio.wait_for(r.read(1), 2)
            if not data:
                raise ConnectionResetError
        await net.stop()
        server.close()
        return took

    took = asyncio.run(scenario())
    assert took >= 0.28  # 150 ms each way


# ---------------------------------------------------------------- async weights and the mode matrix
def test_fedbuff_discounts_the_update_not_its_weight():
    cfg = load_config(None, [])
    assert expected_weight(cfg, 600, False) == 600.0
    assert staleness_scale(0) == 1.0 and staleness_scale(3) == 1.0 / math.sqrt(4.0)


@pytest.mark.parametrize("bad", [
    ["secagg.enabled=true", "async.enabled=true"],
    ["secagg.enabled=true", "comm.compression.kind=topk"],
    ["async.enabled=true", "dp.mode=distributed"],
])
def test_mode_transform_matrix_is_enforced(bad):
    with pytest.raises(ValueError):
        load_config(None, bad)

"""SWIM membership: the pure state machine and the discrete-event simulator (E13)."""

import math
import random

import numpy as np

from dfl.gossip.swim import Ack, Ping, PingReq, Status, SwimConfig, SwimCore, Update
from dfl.gossip.swim_sim import SwimSimConfig, run_seed

ADDRS = {m: f"h:{i}" for i, m in enumerate(["a", "b", "c", "d"])}


def _core(m: str, **kw) -> SwimCore:
    return SwimCore.with_members(m, ADDRS, random.Random(0), SwimConfig(**kw))


def test_ping_is_acked_with_the_same_seq():
    b = _core("b")
    b.receive(0, "a", Ping(7))
    ((dst, msg),) = b.take_messages()
    assert dst == "a" and isinstance(msg, Ack) and msg.seq == 7


def test_probe_timeout_goes_indirect_then_suspect_then_dead():
    a = _core("a", period_ms=1000, ping_timeout_ms=300, indirect_k=2, suspect_ms=3000)
    a.tick(0)
    a.tick(a._next_period)
    start = a._next_period - 1000
    ((target, ping),) = a.take_messages()
    assert isinstance(ping, Ping)
    a.tick(start + 300)
    reqs = a.take_messages()
    assert len(reqs) == 2 and all(isinstance(m, PingReq) and m.target == target for _, m in reqs)
    assert target not in {d for d, _ in reqs}
    a.tick(start + 1000)  # end of the period, no ack
    assert a.status_of(target) == Status.SUSPECT
    assert any(k == "suspect" and m == target for _, k, m, _ in a.take_events())
    a.tick(start + 1000 + 3000)
    assert a.status_of(target) == Status.DEAD
    assert target not in a.alive_members(include_suspect=True)


def test_indirect_ack_counts():
    a = _core("a", indirect_k=1)
    a.tick(0)
    a.tick(a._next_period)
    start = a._next_period - a.cfg.period_ms
    ((target, ping),) = a.take_messages()
    a.tick(start + a.cfg.ping_timeout_ms)
    ((relay, req),) = a.take_messages()
    r = _core(relay)
    r.receive(start + 310, "a", req)
    ((dst, rping),) = r.take_messages()
    assert dst == target
    r.receive(start + 320, target, Ack(rping.seq))
    ((back, ack),) = r.take_messages()
    assert back == "a" and ack.seq == ping.seq
    a.receive(start + 330, relay, ack)
    a.tick(start + a.cfg.period_ms)
    assert a.status_of(target) == Status.ALIVE


def test_refutation_with_incarnation():
    b = _core("b")
    b.receive(0, "a", Ping(1, (Update("b", ADDRS["b"], Status.SUSPECT, 0),)))
    assert b.incarnation == 1
    assert ("refute", "b") in [(k, m) for _, k, m, _ in b.take_events()]
    ((_, ack),) = b.take_messages()
    refute = [u for u in ack.updates if u.member == "b"]
    assert refute == [Update("b", ADDRS["b"], Status.ALIVE, 1)]
    # a member that suspected b at incarnation 0 accepts the refutation and cancels its timer
    c = _core("c", suspect_ms=1000)
    c.merge(0, Update("b", ADDRS["b"], Status.SUSPECT, 0))
    assert c.status_of("b") == Status.SUSPECT
    c.merge(10, refute[0])
    assert c.status_of("b") == Status.ALIVE
    c.tick(5000)
    assert c.status_of("b") == Status.ALIVE
    # stale news cannot undo it: an old-incarnation suspicion or death is ignored
    assert not c.merge(20, Update("b", ADDRS["b"], Status.DEAD, 0))
    assert c.status_of("b") == Status.ALIVE
    # but a suspicion of the new incarnation wins over ALIVE at the same incarnation
    assert c.merge(30, Update("b", ADDRS["b"], Status.SUSPECT, 1))


def test_piggyback_is_bounded_and_retransmitted_log_n_times():
    a = _core("a", max_piggyback=2, retransmit_mult=1.0)
    a.take_messages()
    for i in range(5):
        a.merge(0, Update(f"x{i}", "", Status.ALIVE, 0))
    sends = math.ceil(math.log2(a._n() + 1))
    seen = []
    for s in range(100):
        a.receive(0, "b", Ping(s))
        ((_, ack),) = a.take_messages()
        assert len(ack.updates) <= 2
        seen += [u.member for u in ack.updates]
    for i in range(5):
        assert 1 <= seen.count(f"x{i}") <= sends + 1


def test_join_spreads_membership():
    a = _core("a")
    e = SwimCore("e", "h:9", random.Random(1))
    e.join("a", ADDRS["a"])
    ((dst, join),) = e.take_messages()
    a.receive(0, "e", join)
    assert a.status_of("e") == Status.ALIVE
    ((_, reply),) = a.take_messages()
    e.receive(1, "a", reply)
    assert set(e.alive_members()) == {"a", "b", "c", "d"}


# ---------------------------------------------------------------- simulator
def test_crashed_member_detected_within_expected_time():
    sw = SwimConfig(period_ms=1000, ping_timeout_ms=300, suspect_ms=3000)
    n = 8
    firsts, alls = [], []
    for seed in range(20):
        r = run_seed(seed, SwimSimConfig(nodes=n, duration_ms=40_000, crash_at_ms=(5_000,), swim=sw))
        assert r["undetected"] == 0 and r["fp_dead"] == 0 and r["fp_suspect"] == 0
        firsts.append(r["first_dead_ms"])
        alls.append(r["all_dead_ms"])
    # Worst case with round-robin probing: some member probes it within 2(n - 1) periods,
    # then suspect_ms; the expected first probe is about e/(e - 1) periods.
    bound = 2 * (n - 1) * sw.period_ms + sw.suspect_ms + 100
    assert max(firsts) <= bound
    expected = sw.period_ms * math.e / (math.e - 1) + sw.period_ms + sw.suspect_ms
    assert np.mean(firsts) <= expected
    assert np.mean(alls) <= np.mean(firsts) + 5 * sw.period_ms  # confirmation reaches everyone fast


def test_no_false_positives_without_loss():
    for seed in range(5):
        r = run_seed(seed, SwimSimConfig(nodes=16, duration_ms=60_000, loss=0.0))
        assert r["fp_suspect"] == 0 and r["fp_dead"] == 0


def test_refutation_in_simulation_under_loss():
    """Loss causes false suspicions; incarnation refutation clears (nearly) all of them, and
    a longer suspicion timeout leaves fewer false deaths."""
    short = [run_seed(s, SwimSimConfig(nodes=16, duration_ms=60_000, loss=0.15,
                                       swim=SwimConfig(suspect_ms=2000))) for s in range(3)]
    long = [run_seed(s, SwimSimConfig(nodes=16, duration_ms=60_000, loss=0.15,
                                      swim=SwimConfig(suspect_ms=8000))) for s in range(3)]
    assert sum(r["fp_suspect"] for r in short) > 0
    assert sum(r["fp_dead"] for r in long) <= sum(r["fp_dead"] for r in short)
    assert sum(r["fp_dead"] for r in long) < sum(r["fp_suspect"] for r in long)


def test_churn_rejoin_spreads():
    r = run_seed(1, SwimSimConfig(nodes=12, duration_ms=90_000, churn_per_min=4.0, crash_at_ms=()))
    assert r["crashes"] >= 2 and r["joins"] >= 1
    assert r["join_spread_ms"] == r["join_spread_ms"]  # not nan: every rejoin became known
    assert r["fp_dead"] == 0


# ---------------------------------------------------------------- gRPC peers (dfl.gossip.node)
def _free_ports(k: int) -> list[int]:
    import socket

    socks = [socket.socket() for _ in range(k)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _peers(monkeypatch, tmp_path, n: int, *overrides: str):
    import torch

    from dfl.config import load_config
    from dfl.data import datasets
    from dfl.data.datasets import TensorDataset
    from dfl.gossip.node import Peer, member_id

    def synthetic(name: str = "mnist") -> TensorDataset:
        g = torch.Generator().manual_seed(0)
        centers = torch.randn(10, 1, 28, 28, generator=g)
        ytr, yte = torch.randint(0, 10, (300,), generator=g), torch.randint(0, 10, (100,), generator=g)
        return TensorDataset(name, centers[ytr] + 0.8 * torch.randn(300, 1, 28, 28, generator=g), ytr,
                             centers[yte] + 0.8 * torch.randn(100, 1, 28, 28, generator=g), yte, 10)

    monkeypatch.setattr(datasets, "load_dataset", synthetic)
    cfg = load_config(None, ["device=cpu", f"clients.n={n}", "round.min_participants=1", "train.model=small_cnn",
                             "train.batch_size=16", "gossip.topology=ring", "gossip.local_steps=1", "eval.every=2",
                             "gossip.swim={period_s: 0.2, ping_timeout_s: 0.08, indirect_k: 1, suspect_s: 0.6}",
                             *overrides])
    peers = {member_id(i): f"127.0.0.1:{p}" for i, p in enumerate(_free_ports(n))}
    return [Peer(i, peers, cfg, tmp_path) for i in range(n)], peers


def test_grpc_peers_detect_a_crash(monkeypatch, tmp_path):
    import asyncio

    import grpc

    from dfl.proto import gossip_pb2_grpc as grpc_g

    ps, peers = _peers(monkeypatch, tmp_path, 3)

    async def scenario() -> float:
        servers, ticks = [], []
        for p in ps:
            s = grpc.aio.server()
            grpc_g.add_GossipServicer_to_server(p, s)
            s.add_insecure_port(p.peers[p.id])
            await s.start()
            servers.append(s)
        for p in ps:
            await p._await_peers(5.0)
            ticks.append(asyncio.create_task(p.tick_loop()))
        await asyncio.sleep(1.0)
        assert all(p.core.alive_members() == sorted(set(peers) - {p.id}) for p in ps)  # no false positives
        ticks[2].cancel()
        await servers[2].stop(0)
        t0 = asyncio.get_running_loop().time()
        while asyncio.get_running_loop().time() - t0 < 6.0:
            if all(p.core.status_of("p002") == Status.DEAD for p in ps[:2]):
                break
            await asyncio.sleep(0.05)
        took = asyncio.get_running_loop().time() - t0
        for t in ticks[:2]:
            t.cancel()
        for s in servers[:2]:
            await s.stop(0)
        return took

    took = asyncio.run(scenario())
    assert all(p.core.status_of("p002") == Status.DEAD for p in ps[:2])
    assert took < 2 * 2 * 0.2 + 0.6 + 1.0  # 2(n-1) periods + suspicion + slack


def test_grpc_peers_learn_and_exchange(monkeypatch, tmp_path):
    import asyncio

    ps, _ = _peers(monkeypatch, tmp_path, 3, "gossip.steps=4")

    async def scenario():
        return await asyncio.gather(*(p.main(int(p.peers[p.id].rpartition(":")[2]), None, 0.5) for p in ps))

    out = asyncio.run(scenario())
    assert [s["steps"] for s in out] == [4, 4, 4]
    assert sum(s["exchanges"] for s in out) >= 9 and sum(s["failed"] for s in out) <= 3
    assert all((tmp_path / "gossip" / f"{s['member']}.safetensors").exists() for s in out)

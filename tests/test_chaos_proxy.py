"""The chaos proxy against local echo/source servers: delay, bandwidth, partitions, live swaps."""

import asyncio
import contextlib
import time

import pytest

from dfl.chaos.proxy import LinkProxy
from dfl.chaos.rules import Rule, RuleSet, combine


async def _echo_server():
    async def handle(r, w):
        try:
            while data := await r.read(65536):
                w.write(data)
                await w.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            w.close()

    s = await asyncio.start_server(handle, "127.0.0.1", 0)
    return s, s.sockets[0].getsockname()[1]


async def _source_server(n: int):
    async def handle(r, w):
        w.write(b"x" * n)
        await w.drain()
        w.close()

    s = await asyncio.start_server(handle, "127.0.0.1", 0)
    return s, s.sockets[0].getsockname()[1]


async def _proxy(port: int, rule: Rule | None = None) -> LinkProxy:
    p = LinkProxy(0, f"127.0.0.1:{port}", name="echo", baseline=rule, seed=0)
    await p.start()
    return p


async def _rtt(r, w, msg=b"ping") -> float:
    t0 = time.perf_counter()
    w.write(msg)
    await w.drain()
    await r.readexactly(len(msg))
    return time.perf_counter() - t0


def test_combine_layers():
    r = combine([Rule(delay_ms=10, loss=0.5), Rule(delay_ms=5, rate_kbit=100, loss=0.5),
                 Rule(partition="blackhole")])
    assert r.delay_ms == 15 and r.rate_kbit == 100 and abs(r.loss - 0.75) < 1e-12
    assert r.partition == "blackhole"
    assert combine([Rule(partition="blackhole"), Rule(partition="reject")]).partition == "reject"
    rs = RuleSet(Rule(delay_ms=1))
    rs.set("f1", Rule(delay_ms=2))
    rs.set("f2", Rule(partition="reject"))
    rs.clear("f2")
    assert rs.effective == Rule(delay_ms=3)
    rs.clear()
    assert rs.effective == Rule(delay_ms=1)
    with pytest.raises(ValueError):
        Rule.from_dict({"delay": 3})


def test_delay_measured():
    async def go():
        srv, port = await _echo_server()
        p = await _proxy(port, Rule(delay_ms=100))
        r, w = await asyncio.open_connection("127.0.0.1", p.listen_port)
        rtts = [await _rtt(r, w) for _ in range(3)]
        w.close()
        await p.stop()
        srv.close()
        return rtts

    rtts = asyncio.run(go())
    for rtt in rtts:  # one-way delay applies in each direction
        assert 0.19 <= rtt < 0.40, rtts


def test_bandwidth_within_20_percent():
    n = 400_000
    rate_kbit = 3200.0  # 400 KB/s: about one second

    async def go():
        srv, port = await _source_server(n)
        p = await _proxy(port, Rule(rate_kbit=rate_kbit))
        r, w = await asyncio.open_connection("127.0.0.1", p.listen_port)
        t0 = time.perf_counter()
        got = len(await r.read(-1))
        dt = time.perf_counter() - t0
        w.close()
        await p.stop()
        srv.close()
        return got, dt, p.stats.bytes_down

    got, dt, down = asyncio.run(go())
    assert got == n and down == n
    measured = n / dt
    expected = rate_kbit * 1000 / 8
    assert 0.8 * expected <= measured <= 1.2 * expected, (measured, expected)


def test_blackhole_causes_client_timeout_and_heals():
    async def go():
        srv, port = await _echo_server()
        p = await _proxy(port)
        r, w = await asyncio.open_connection("127.0.0.1", p.listen_port)
        assert await _rtt(r, w) < 0.2
        p.set_rule("part", Rule(partition="blackhole"))
        w.write(b"held")
        await w.drain()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(r.readexactly(4), 0.5)
        # a new connection is accepted but never forwarded
        r2, w2 = await asyncio.open_connection("127.0.0.1", p.listen_port)
        w2.write(b"new!")
        await w2.drain()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(r2.readexactly(4), 0.5)
        p.clear_rule("part")  # healed: held data arrives late, in order
        assert await asyncio.wait_for(r.readexactly(4), 2.0) == b"held"
        assert await asyncio.wait_for(r2.readexactly(4), 2.0) == b"new!"
        stats = p.stats
        for x in (w, w2):
            x.close()
        await p.stop()
        srv.close()
        return stats

    stats = asyncio.run(go())
    assert stats.blackholed == 1 and stats.connections == 2


def test_reject_causes_connection_error():
    async def go():
        srv, port = await _echo_server()
        p = await _proxy(port)
        r, w = await asyncio.open_connection("127.0.0.1", p.listen_port)
        assert await _rtt(r, w) < 0.2
        p.set_rule("part", Rule(partition="reject"))  # existing connection is reset
        errors = 0
        with contextlib.suppress(asyncio.TimeoutError):
            try:
                w.write(b"ping")
                await w.drain()
                data = await asyncio.wait_for(r.read(4), 2.0)
                errors += data == b""
            except (ConnectionError, OSError):
                errors += 1
        r2, w2 = await asyncio.open_connection("127.0.0.1", p.listen_port)  # new one: reset at once
        try:
            w2.write(b"ping")
            await w2.drain()
            data = await asyncio.wait_for(r2.read(4), 2.0)
            errors += data == b""
        except (ConnectionError, OSError):
            errors += 1
        stats = p.stats
        await p.stop()
        srv.close()
        return errors, stats

    errors, stats = asyncio.run(go())
    assert errors == 2
    assert stats.rejected == 1 and stats.resets >= 1


def test_rules_swap_live_on_open_connection():
    async def go():
        srv, port = await _echo_server()
        p = await _proxy(port)
        r, w = await asyncio.open_connection("127.0.0.1", p.listen_port)
        fast = await _rtt(r, w)
        p.set_rule("slow", Rule(delay_ms=150))
        slow = await _rtt(r, w)
        p.clear_rule("slow")
        again = await _rtt(r, w)
        w.close()
        await p.stop()
        srv.close()
        return fast, slow, again

    fast, slow, again = asyncio.run(go())
    assert fast < 0.1 and slow >= 0.29 and again < 0.1, (fast, slow, again)


def test_loss_stalls_and_rst():
    async def go():
        srv, port = await _echo_server()
        p = await _proxy(port, Rule(loss=1.0))
        r, w = await asyncio.open_connection("127.0.0.1", p.listen_port)
        stalled = await _rtt(r, w)  # one stall each way: >= 2 * 200 ms
        p.clear_rule()
        p.set_rule("baseline", Rule(rst_prob=1.0))
        try:
            w.write(b"ping")
            await w.drain()
            reset = await asyncio.wait_for(r.read(4), 2.0) == b""
        except (ConnectionError, OSError):
            reset = True
        stats = p.stats
        await p.stop()
        srv.close()
        return stalled, reset, stats

    stalled, reset, stats = asyncio.run(go())
    assert stalled >= 0.39 and reset and stats.stalls >= 2 and stats.resets == 1

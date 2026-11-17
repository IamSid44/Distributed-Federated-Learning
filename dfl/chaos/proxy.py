"""Userspace TCP chaos proxy: one listener per (source node -> destination endpoint) link.

    python -m dfl.chaos.proxy --listen 9000 --upstream host:7000 [--delay-ms 50 --rate-kbit 8000 ...]

No root, no tc netem: every cross-process connection of a deployment dials its node's proxy
(through dfl.net.routes), and the proxy forwards to the real endpoint, applying the link's
current rule (dfl.chaos.rules) to each chunk of up to 64 KB, in both directions:

  reader stage: read a chunk; hold it while the link is blackholed; reset the connection on
                reject or with probability rst_prob; take tokens from the direction's bucket;
                compute release = max(previous release, now + delay + jitter + loss stall)
  writer stage: sleep until release, write, drain (backpressure propagates to the sender)

Because release times never decrease, chunks are never reordered. A blackholed link accepts
new connections but does not dial upstream until the partition lifts, and holds data in flight,
so callers see timeouts, and a healed partition delivers late, like TCP retransmissions would.
A reject partition resets every connection (existing and new), so callers see connection errors.
Rules are hot-swappable with `set_rule` / `clear_rule`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import random
import socket
import struct
import sys
import time
from dataclasses import asdict, dataclass

from dfl.chaos.rules import Rule, RuleSet

CHUNK = 64 * 1024
QUEUE_CHUNKS = 256           # in-flight chunks per direction before backpressure
CONNECT_TIMEOUT_S = 5.0
BLACKHOLE_BUFFER = 4 << 20   # bytes read from a caller while its connection waits on a partition
STALL_BASE_S = 0.2
STALL_MAX_EXP = 6
log = logging.getLogger("dfl.chaos.proxy")


def _split(addr: str) -> tuple[str, int]:
    host, _, port = addr.rpartition(":")
    return host, int(port)


def reset(writer: asyncio.StreamWriter | None) -> None:
    """Close with RST instead of FIN (SO_LINGER on, timeout 0)."""
    if writer is None:
        return
    sock = writer.get_extra_info("socket")
    if sock is not None:
        fmt = "HH" if sys.platform == "win32" else "ii"   # struct linger: u_short pair on Windows
        with contextlib.suppress(OSError, ValueError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(fmt, 1, 0))
    with contextlib.suppress(Exception):
        writer.transport.abort()


class _Reset(Exception):
    pass


@dataclass
class LinkStats:
    connections: int = 0
    active: int = 0
    rejected: int = 0
    blackholed: int = 0       # connections that had to wait for a partition to lift
    resets: int = 0           # connections reset by rst_prob or a reject partition
    upstream_errors: int = 0
    bytes_up: int = 0         # caller -> upstream
    bytes_down: int = 0
    stalls: int = 0           # chunks delayed by the loss model


class TokenBucket:
    """Bytes/s cap with a small burst; goes into debt and sleeps it off, so it is exact on average."""

    def __init__(self) -> None:
        self.tokens = 0.0
        self.last: float | None = None

    async def take(self, n: int, rate: float) -> None:
        burst = max(16384.0, rate * 0.02)
        now = time.monotonic()
        if self.last is None:
            self.tokens = burst
        else:
            self.tokens = min(burst, self.tokens + (now - self.last) * rate)
        self.last = now
        self.tokens -= n
        if self.tokens < 0:
            await asyncio.sleep(-self.tokens / rate)


class _Conn:
    def __init__(self, proxy: LinkProxy, c_reader, c_writer):
        self.p = proxy
        self.cr, self.cw = c_reader, c_writer
        self.ur: asyncio.StreamReader | None = None
        self.uw: asyncio.StreamWriter | None = None
        self.tasks: list[asyncio.Task] = []

    def reset(self) -> None:
        reset(self.cw)
        reset(self.uw)
        for t in self.tasks:
            t.cancel()

    async def _pipe(self, src: asyncio.StreamReader, dst: asyncio.StreamWriter, up: bool,
                    pending: list[bytes]) -> None:
        p, st = self.p, self.p.stats
        q: asyncio.Queue = asyncio.Queue(QUEUE_CHUNKS)
        bucket = TokenBucket()

        async def reader() -> None:
            prev, losses = 0.0, 0
            while True:
                rule = p.rules.effective
                if pending:
                    data = pending.pop(0)
                else:
                    rate = rule.rate_Bps
                    size = CHUNK if rate is None else min(CHUNK, max(1024, int(rate / 50)))
                    data = await src.read(size)
                if not data:
                    await q.put((0.0, None))
                    return
                while p.rules.effective.partition == "blackhole":
                    await p.rules.changed()
                rule = p.rules.effective
                if rule.partition == "reject" or (rule.rst_prob and p.rng.random() < rule.rst_prob):
                    raise _Reset
                if rule.rate_Bps is not None:
                    await bucket.take(len(data), rule.rate_Bps)
                stall = 0.0
                if rule.loss and p.rng.random() < rule.loss:
                    stall = STALL_BASE_S * 2 ** min(losses, STALL_MAX_EXP)
                    losses += 1
                    st.stalls += 1
                else:
                    losses = 0
                d = rule.delay_ms
                if rule.jitter_ms:
                    d += p.rng.uniform(-rule.jitter_ms, rule.jitter_ms)
                now = time.monotonic()
                prev = max(prev, now + max(0.0, d) / 1000.0 + stall)
                await q.put((prev, data))

        async def writer() -> None:
            while True:
                release, data = await q.get()
                if data is None:
                    if dst.can_write_eof():
                        with contextlib.suppress(OSError, RuntimeError):
                            dst.write_eof()
                    return
                wait = release - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                dst.write(data)
                await dst.drain()
                if up:
                    st.bytes_up += len(data)
                else:
                    st.bytes_down += len(data)

        rt, wt = asyncio.ensure_future(reader()), asyncio.ensure_future(writer())
        try:
            done, _ = await asyncio.wait({rt, wt}, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                if not t.cancelled() and t.exception() is not None:
                    raise t.exception()
            await wt  # the reader finished cleanly (EOF): let the writer drain the queue
        finally:
            rt.cancel()
            wt.cancel()

    async def run(self) -> None:
        p, st = self.p, self.p.stats
        pending: list[bytes] = []
        if p.rules.effective.partition == "blackhole":
            st.blackholed += 1
            if not await self._hold(pending):
                return
        if p.rules.effective.partition == "reject":
            st.rejected += 1
            reset(self.cw)
            return
        try:
            self.ur, self.uw = await asyncio.wait_for(asyncio.open_connection(*p.upstream), CONNECT_TIMEOUT_S)
        except (TimeoutError, OSError):
            st.upstream_errors += 1
            reset(self.cw)  # the caller sees the refusal as a reset
            return
        with contextlib.suppress(OSError):
            self.uw.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.tasks = [asyncio.ensure_future(self._pipe(self.cr, self.uw, True, pending)),
                      asyncio.ensure_future(self._pipe(self.ur, self.cw, False, []))]
        try:
            done, _ = await asyncio.wait(self.tasks, return_when=asyncio.FIRST_EXCEPTION)
            if any(not t.cancelled() and t.exception() is not None for t in done):
                raise next(t.exception() for t in done if not t.cancelled() and t.exception() is not None)
        except _Reset:
            st.resets += 1
            self.reset()
        except (OSError, asyncio.IncompleteReadError, RuntimeError):
            self.reset()
        except asyncio.CancelledError:
            self.reset()
            raise
        finally:
            for t in self.tasks:
                t.cancel()
            for w in (self.cw, self.uw):
                with contextlib.suppress(Exception):
                    w.close()

    async def _hold(self, pending: list[bytes]) -> bool:
        """Wait out a blackhole, buffering what the caller sends. False if the caller left."""
        p = self.p
        buffered = 0
        read: asyncio.Task | None = None
        try:
            while p.rules.effective.partition == "blackhole":
                if read is None and buffered < BLACKHOLE_BUFFER:
                    read = asyncio.ensure_future(self.cr.read(CHUNK))
                change = asyncio.ensure_future(p.rules.changed())
                waits = {change} | ({read} if read is not None else set())
                done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                change.cancel()
                if read is not None and read in done:
                    data = read.result()
                    read = None
                    if not data:
                        with contextlib.suppress(Exception):
                            self.cw.close()
                        return False
                    pending.append(data)
                    buffered += len(data)
            return True
        except (OSError, ConnectionError):
            return False
        finally:
            if read is not None:
                read.cancel()


class LinkProxy:
    """One chaos link: listens on listen_host:listen_port and forwards to `upstream`."""

    def __init__(self, listen_port: int, upstream: str, name: str = "", listen_host: str = "127.0.0.1",
                 baseline: Rule | None = None, seed: int | None = None):
        self.listen_host, self.listen_port = listen_host, int(listen_port)
        self.upstream_addr = upstream
        self.upstream = _split(upstream)
        self.name = name or upstream
        self.rules = RuleSet(baseline)
        self.stats = LinkStats()
        self.rng = random.Random(seed)
        self.conns: set[_Conn] = set()
        self._server: asyncio.base_events.Server | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.listen_host, self.listen_port,
                                                  reuse_address=sys.platform != "win32")
        self.listen_port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        for c in list(self.conns):
            c.reset()
        if self._server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 2.0)

    def set_rule(self, key: str, rule: Rule) -> None:
        self.rules.set(key, rule)
        self._enforce()

    def clear_rule(self, key: str | None = None) -> None:
        self.rules.clear(key)

    def _enforce(self) -> None:
        if self.rules.effective.partition == "reject":
            for c in list(self.conns):
                self.stats.resets += 1
                c.reset()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError):
            writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.stats.connections += 1
        self.stats.active += 1
        c = _Conn(self, reader, writer)
        self.conns.add(c)
        try:
            await c.run()
        except Exception as e:  # one broken connection must not take the proxy down
            log.debug("link %s: connection error %r", self.name, e)
            c.reset()
        finally:
            self.conns.discard(c)
            self.stats.active -= 1

    def status(self) -> dict:
        return {"listen_port": self.listen_port, "upstream": self.upstream_addr, "dst_name": self.name,
                "rules": self.rules.to_dict(), "stats": asdict(self.stats)}


async def _main(a: argparse.Namespace) -> None:
    rule = Rule(delay_ms=a.delay_ms, jitter_ms=a.jitter_ms, rate_kbit=a.rate_kbit, loss=a.loss,
                rst_prob=a.rst_prob, partition=a.partition)
    p = LinkProxy(a.listen, a.upstream, listen_host=a.host, baseline=rule, seed=a.seed)
    await p.start()
    print(f"proxy 127.0.0.1:{p.listen_port} -> {a.upstream}: {rule}", flush=True)
    await asyncio.Event().wait()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--delay-ms", type=float, default=0.0)
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--rate-kbit", type=float, default=None)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--rst-prob", type=float, default=0.0)
    ap.add_argument("--partition", choices=["blackhole", "reject"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_main(ap.parse_args(argv)))


if __name__ == "__main__":
    main(sys.argv[1:])

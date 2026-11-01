"""A TCP fault proxy, one per directed link: the network half of the chaos engine.

Bytes really cross it, so the faults are network faults the processes cannot tell from a bad
link, not sleeps inside the application. Modelled on Toxiproxy's link faults (and on what
`tc netem` does on Linux, which the Docker deployment uses instead):

  delay_ms, jitter_ms  each chunk is delivered delay +- jitter after it arrived, in order
  rate_kbps            bandwidth cap (token bucket), so large uploads take proportionally long
  down                 partition: open connections are reset and new ones refused until healed

A link is configured while traffic flows; changes apply to bytes that arrive afterwards.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field


@dataclass
class LinkFaults:
    delay_ms: float = 0.0
    jitter_ms: float = 0.0
    rate_kbps: float = 0.0  # 0: unlimited
    down: bool = False


@dataclass
class Link:
    name: str
    listen: tuple[str, int]
    upstream: tuple[str, int]
    faults: LinkFaults = field(default_factory=LinkFaults)
    bytes_up: int = 0
    bytes_down: int = 0
    _server: asyncio.base_events.Server | None = None
    _conns: set = field(default_factory=set)
    _rng: random.Random = field(default_factory=lambda: random.Random(0))

    @property
    def address(self) -> str:
        return f"{self.listen[0]}:{self.listen[1]}"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, *self.listen)

    async def stop(self) -> None:
        self._reset_all()
        if self._server:
            self._server.close()

    def set(self, **kw) -> None:
        """Change faults, e.g. set(delay_ms=300) or set(down=True)."""
        for k, v in kw.items():
            if not hasattr(self.faults, k):
                raise KeyError(f"unknown link fault {k!r}")
            setattr(self.faults, k, v)
        if self.faults.down:
            self._reset_all()

    def heal(self) -> None:
        self.faults = LinkFaults()

    def _reset_all(self) -> None:
        for w in list(self._conns):
            try:
                w.transport.abort()  # RST, like a dropped link
            except Exception:
                pass
        self._conns.clear()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.faults.down:
            writer.transport.abort()
            return
        try:
            ur, uw = await asyncio.open_connection(*self.upstream)
        except OSError:
            writer.transport.abort()
            return
        self._conns.update((writer, uw))
        up = asyncio.create_task(self._pipe(reader, uw, "up"))
        down = asyncio.create_task(self._pipe(ur, writer, "down"))
        await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
        for t in (up, down):
            t.cancel()
        for w in (writer, uw):
            self._conns.discard(w)
            try:
                w.close()
            except Exception:
                pass

    async def _pipe(self, src: asyncio.StreamReader, dst: asyncio.StreamWriter, direction: str) -> None:
        """Reader timestamps chunks; the sender releases each when due, so delay never reorders."""
        q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        async def send() -> None:
            next_free = 0.0
            while True:
                due, data = await q.get()
                if data is None:
                    return
                f = self.faults
                if f.rate_kbps > 0:  # serialise at the capped rate
                    start = max(due, next_free)
                    next_free = start + len(data) * 8 / (f.rate_kbps * 1000)
                    due = next_free
                wait = due - loop.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    dst.write(data)
                    await dst.drain()
                except (ConnectionError, OSError):
                    return
                if direction == "up":
                    self.bytes_up += len(data)
                else:
                    self.bytes_down += len(data)

        sender = asyncio.create_task(send())
        try:
            while True:
                try:
                    data = await src.read(65536)
                except (ConnectionError, OSError):  # the peer or a partition reset the connection
                    break
                if not data:
                    break
                f = self.faults
                d = f.delay_ms + (self._rng.uniform(-f.jitter_ms, f.jitter_ms) if f.jitter_ms else 0.0)
                await q.put((loop.time() + max(d, 0.0) / 1000.0, data))
        finally:
            await q.put((0.0, None))
            try:
                await sender
            except (ConnectionError, OSError, asyncio.CancelledError):
                pass


class Network:
    """All links of one deployment, keyed by name ("c003->blob1", "r0->r2", ...)."""

    def __init__(self) -> None:
        self.links: dict[str, Link] = {}

    async def add(self, name: str, listen_port: int, upstream: str) -> Link:
        host, port = upstream.rsplit(":", 1)
        link = Link(name, ("127.0.0.1", listen_port), (host, int(port)))
        await link.start()
        self.links[name] = link
        return link

    def select(self, src: str | None = None, dst: str | None = None) -> list[Link]:
        """Links leaving `src` and/or entering `dst` (names are 'src->dst')."""
        out = []
        for name, link in self.links.items():
            s, d = name.split("->")
            if (src is None or s == src) and (dst is None or d == dst):
                out.append(link)
        return out

    async def stop(self) -> None:
        for link in self.links.values():
            await link.stop()

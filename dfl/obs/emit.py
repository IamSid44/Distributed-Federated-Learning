"""Non-blocking event emitter for live observability.

    from dfl.obs import emit
    emit.configure(run_dir / "obs", node="r0")       # optional local JSONL copy
    emit.emit("round", round_id=3, phase="collecting")

Every record is one JSON object {ts (unix float), node, stream, **fields}. When configured with a
local directory, records are appended to `<local_dir>/<node>.jsonl` (one file per process, so
processes sharing a run directory never interleave writes). When env `DFL_OBS_ADDR=host:port` is
set (or `configure(push=...)`, the env wins), records are also pushed as newline-delimited JSON
over TCP by a daemon thread. The push queue is bounded and drops the oldest record when full, so
a slow or dead collector never blocks the caller; `stats()` reports {sent, dropped}.
"""

from __future__ import annotations

import atexit
import collections
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, TextIO

ENV_ADDR = "DFL_OBS_ADDR"
ENV_NODE = "DFL_OBS_NODE"
QUEUE_SIZE = 10_000
CONNECT_TIMEOUT_S = 1.0
SEND_TIMEOUT_S = 2.0
MAX_BACKOFF_S = 2.0


def _default(o: Any) -> Any:
    if hasattr(o, "item"):  # numpy / torch scalars
        try:
            return o.item()
        except Exception:  # arrays and the like: fall through to str
            pass
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def _parse_addr(addr: str) -> tuple[str, int]:
    host, _, port = addr.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"obs address must be host:port, got {addr!r}")
    return host, int(port)


class _Pusher:
    """Background TCP sender with a bounded drop-oldest queue."""

    def __init__(self, addr: str, maxlen: int):
        self.addr = _parse_addr(addr)
        self.maxlen = maxlen
        self.q: collections.deque[bytes] = collections.deque()
        self.cv = threading.Condition()
        self.stop = False
        self.stop_ev = threading.Event()  # backoff sleeps on this, so new records do not cut it short
        self.sent = 0
        self.dropped = 0
        self.inflight = 0
        self.pid = os.getpid()
        self.sock: socket.socket | None = None
        self.thread = threading.Thread(target=self._run, name="dfl-obs-push", daemon=True)
        self.thread.start()

    def put(self, line: bytes) -> None:
        with self.cv:
            if len(self.q) >= self.maxlen:
                self.q.popleft()
                self.dropped += 1
            self.q.append(line)
            self.cv.notify()

    def _connect(self) -> socket.socket | None:
        try:
            s = socket.create_connection(self.addr, timeout=CONNECT_TIMEOUT_S)
        except OSError:
            return None
        s.settimeout(SEND_TIMEOUT_S)
        return s

    def _run(self) -> None:
        backoff = 0.05
        while True:
            with self.cv:
                while not self.q and not self.stop:
                    self.cv.wait()
                if self.stop and not self.q:
                    break
            if self.sock is None:
                self.sock = self._connect()
                if self.sock is None:
                    if self.stop_ev.wait(backoff):
                        break
                    backoff = min(backoff * 2, MAX_BACKOFF_S)
                    continue
                backoff = 0.05
            with self.cv:
                batch = list(self.q)
                self.q.clear()
                self.inflight = len(batch)
            try:
                self.sock.sendall(b"".join(batch))
                ok = True
            except OSError:
                ok = False
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None
            with self.cv:
                self.inflight = 0
                if ok:
                    self.sent += len(batch)
                else:
                    self.dropped += len(batch)  # unknown how much the peer got; count it lost
                self.cv.notify_all()
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass

    def flush(self, timeout: float) -> bool:
        """Wait until everything queued so far was sent (or dropped). True if drained in time."""
        end = time.monotonic() + timeout
        with self.cv:
            while self.q or self.inflight:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self.cv.wait(min(left, 0.05))
        return True

    def close(self, timeout: float) -> None:
        self.flush(timeout)
        with self.cv:
            self.stop = True
            self.dropped += len(self.q)
            self.q.clear()
            self.cv.notify_all()
        self.stop_ev.set()
        self.thread.join(timeout=max(timeout, 0.1))


_lock = threading.Lock()
_node: str | None = None
_local_dir: Path | None = None
_file: TextIO | None = None
_push_cfg: str | None = None
_queue_size = QUEUE_SIZE
_pusher: _Pusher | None = None
_pusher_addr: str | None = None
_counts = {"sent": 0, "dropped": 0}  # totals of pushers already closed


def configure(local_dir: str | Path | None = None, node: str | None = None, *, push: str | None = None,
              queue_size: int = QUEUE_SIZE) -> None:
    """Set this process's node id, local JSONL directory and (fallback) push address."""
    global _node, _local_dir, _file, _push_cfg, _queue_size
    with _lock:
        if node is not None:
            _node = node
        if _file is not None:
            _file.close()
            _file = None
        _local_dir = Path(local_dir) if local_dir is not None else None
        _push_cfg = push
        _queue_size = int(queue_size)
        _close_pusher_locked(0.0)


def node() -> str:
    return _node or os.environ.get(ENV_NODE) or f"{socket.gethostname()}:{os.getpid()}"


def _push_addr() -> str | None:
    return os.environ.get(ENV_ADDR) or _push_cfg


def _close_pusher_locked(timeout: float) -> None:
    global _pusher, _pusher_addr
    if _pusher is not None:
        _pusher.close(timeout)
        _counts["sent"] += _pusher.sent
        _counts["dropped"] += _pusher.dropped
    _pusher, _pusher_addr = None, None


def _get_pusher_locked() -> _Pusher | None:
    global _pusher, _pusher_addr
    addr = _push_addr()
    if _pusher is not None and (_pusher_addr != addr or _pusher.pid != os.getpid()):
        if _pusher.pid != os.getpid():  # forked child: the parent's thread does not exist here
            _pusher = None
        else:
            _close_pusher_locked(0.0)
    if addr and _pusher is None:
        try:
            _pusher, _pusher_addr = _Pusher(addr, _queue_size), addr
        except ValueError:
            return None
    return _pusher


def emit(stream: str, **fields: Any) -> None:
    """Record one event. Never raises and never waits on the network."""
    global _file
    try:
        rec = {"ts": time.time(), "node": node(), "stream": stream, **fields}
        line = json.dumps(rec, default=_default, separators=(",", ":")) + "\n"
        with _lock:
            if _local_dir is not None:
                if _file is None:
                    _local_dir.mkdir(parents=True, exist_ok=True)
                    safe = node().replace(":", "_").replace("/", "_").replace("\\", "_")
                    _file = (_local_dir / f"{safe}.jsonl").open("a", encoding="utf-8")
                _file.write(line)
                _file.flush()  # failpoints exit with os._exit: nothing buffered may be lost
            p = _get_pusher_locked()
        if p is not None:
            p.put(line.encode())
    except Exception:  # observability must never break the caller
        pass


def stats() -> dict[str, int]:
    with _lock:
        sent, dropped = _counts["sent"], _counts["dropped"]
        if _pusher is not None:
            with _pusher.cv:
                sent += _pusher.sent
                dropped += _pusher.dropped
    return {"sent": sent, "dropped": dropped}


def flush(timeout: float = 1.0) -> bool:
    """Block until queued records are pushed (tests, clean shutdown). True if drained."""
    p = _pusher
    return p.flush(timeout) if p is not None else True


def reset() -> None:
    """Close the file and the pusher and forget all settings (tests)."""
    global _node, _local_dir, _file, _push_cfg, _queue_size
    with _lock:
        if _file is not None:
            _file.close()
        _close_pusher_locked(0.0)
        _node, _local_dir, _file, _push_cfg, _queue_size = None, None, None, None, QUEUE_SIZE
        _counts.update(sent=0, dropped=0)


@atexit.register
def _shutdown() -> None:
    try:
        flush(0.5)
    except Exception:
        pass

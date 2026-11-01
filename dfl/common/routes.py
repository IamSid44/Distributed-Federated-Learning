"""Per-process address rewriting, so the chaos engine can put a fault proxy on any link.

The chaos engine starts one proxy per directed link (e.g. client 3 -> blob node 1) and gives
each process DFL_ROUTES, a JSON map {upstream address: proxy address}. Every gRPC channel is
opened through route(), so a process talks to its peers through its own proxies while the
shared config (and therefore its hash) stays identical across processes.
"""

from __future__ import annotations

import json
import os
from functools import cache


@cache
def _routes() -> dict[str, str]:
    raw = os.environ.get("DFL_ROUTES", "")
    return json.loads(raw) if raw else {}


def route(addr: str) -> str:
    return _routes().get(addr, addr)

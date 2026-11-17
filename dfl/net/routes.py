"""Logical -> physical address mapping, so chaos proxies can sit on any link.

Configs name every endpoint by its logical "host:port". A node agent that runs proxies writes a
JSON file {logical: physical} (physical is usually "127.0.0.1:<proxy port>") and points env
`DFL_ROUTES` at it (or sets it to the inline JSON object itself, a value starting with `{`);
every process dials `resolve(addr)` instead of `addr`. Unset or missing file: identity.
Listening sockets always bind their logical port; only outgoing dials are rerouted.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

ENV = "DFL_ROUTES"

_lock = threading.Lock()
_table: dict[str, str] | None = None
_source: str | None = None


def _load(path: str | None) -> dict[str, str]:
    """`path` is a file name, or the JSON object itself when it starts with `{`."""
    if not path:
        return {}
    if path.lstrip().startswith("{"):
        text, where = path, "DFL_ROUTES"
    else:
        p = Path(path)
        if not p.is_file():
            return {}
        text, where = p.read_text(encoding="utf-8"), str(p)
    data = json.loads(text or "{}")
    if not isinstance(data, dict):
        raise ValueError(f"{where}: routes must be a JSON object {{logical: physical}}")
    return {str(k): str(v) for k, v in data.items()}


def table() -> dict[str, str]:
    """The current mapping (cached until `reload()` or until DFL_ROUTES changes)."""
    global _table, _source
    path = os.environ.get(ENV)
    with _lock:
        if _table is None or path != _source:
            _table, _source = _load(path), path
        return _table


def resolve(addr: str) -> str:
    """Physical address to dial for the logical `addr`; `addr` itself when it has no route."""
    return table().get(addr, addr)


def reload() -> None:
    """Forget the cached mapping; the next `resolve` rereads the file."""
    global _table, _source
    with _lock:
        _table, _source = None, None

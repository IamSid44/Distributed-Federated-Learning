"""Link rules for the userspace chaos proxy, and how layered rules combine.

A rule describes what one proxied link does to the bytes it carries, per direction:

  delay_ms, jitter_ms  one-way delay d + U(-j, +j) per chunk, clipped at 0; never reorders
  rate_kbit            token-bucket bandwidth cap in kilobit/s (None: unlimited)
  loss                 per-chunk probability of a "lost segment": the chunk stalls 200 ms * 2^k
                       (k = consecutive losses, like TCP's retransmission backoff)
  rst_prob             per-chunk probability that the connection is reset (RST, SO_LINGER 0)
  partition            None | "blackhole" (accept, never forward) | "reject" (RST every connection)

A link holds named layers ("baseline", one per injected fault), so a fault can be removed
without disturbing the others. Layers combine: delays and jitters add, the tightest rate wins,
losses compound (1 - prod(1 - p)), the largest rst_prob wins, and any partition wins (reject
over blackhole).
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, fields
from typing import Any

PARTITIONS = ("blackhole", "reject")
BASELINE = "baseline"


@dataclass(frozen=True)
class Rule:
    delay_ms: float = 0.0
    jitter_ms: float = 0.0
    rate_kbit: float | None = None
    loss: float = 0.0
    rst_prob: float = 0.0
    partition: str | None = None

    def __post_init__(self) -> None:
        if self.delay_ms < 0 or self.jitter_ms < 0:
            raise ValueError("delay_ms and jitter_ms must be >= 0")
        if self.rate_kbit is not None and self.rate_kbit <= 0:
            raise ValueError("rate_kbit must be > 0 or None")
        for k in ("loss", "rst_prob"):
            if not 0.0 <= getattr(self, k) <= 1.0:
                raise ValueError(f"{k} must be in [0, 1]")
        if self.partition not in (None, *PARTITIONS):
            raise ValueError(f"partition must be None or one of {PARTITIONS}")

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> Rule:
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown rule keys {sorted(bad)}; allowed {sorted(known)}")
        for k in ("delay_ms", "jitter_ms", "loss", "rst_prob"):
            if k in d:
                d[k] = float(d[k])
        if d.get("rate_kbit") is not None:
            d["rate_kbit"] = float(d["rate_kbit"])
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def rate_Bps(self) -> float | None:  # noqa: N802
        return None if self.rate_kbit is None else self.rate_kbit * 1000.0 / 8.0

    @property
    def is_noop(self) -> bool:
        return self == Rule()


def combine(rules: list[Rule]) -> Rule:
    """Effective rule of several layers (see module docstring)."""
    if not rules:
        return Rule()
    keep = 1.0
    rates = [r.rate_kbit for r in rules if r.rate_kbit is not None]
    parts = {r.partition for r in rules if r.partition}
    for r in rules:
        keep *= 1.0 - r.loss
    return Rule(delay_ms=sum(r.delay_ms for r in rules), jitter_ms=sum(r.jitter_ms for r in rules),
                rate_kbit=min(rates) if rates else None, loss=1.0 - keep,
                rst_prob=max(r.rst_prob for r in rules),
                partition="reject" if "reject" in parts else ("blackhole" if parts else None))


class RuleSet:
    """Named rule layers of one link. Changes are visible to running pumps immediately; code
    waiting for a partition to lift awaits `changed()`."""

    def __init__(self, baseline: Rule | None = None):
        self.layers: dict[str, Rule] = {}
        if baseline is not None and not baseline.is_noop:
            self.layers[BASELINE] = baseline
        self.effective = combine(list(self.layers.values()))
        self.version = 0
        self._event: asyncio.Event | None = None

    def _changed(self) -> None:
        self.effective = combine(list(self.layers.values()))
        self.version += 1
        if self._event is not None:
            self._event.set()
            self._event = None

    def set(self, key: str, rule: Rule) -> None:
        self.layers[key] = rule
        self._changed()

    def clear(self, key: str | None = None) -> None:
        """Remove one layer; None removes every layer except the baseline."""
        if key is None:
            for k in [k for k in self.layers if k != BASELINE]:
                del self.layers[k]
        else:
            self.layers.pop(key, None)
        self._changed()

    async def changed(self) -> None:
        """Wait for the next change (call from the event loop that owns the proxy)."""
        if self._event is None:
            self._event = asyncio.Event()
        await self._event.wait()

    def to_dict(self) -> dict[str, Any]:
        return {"layers": {k: v.to_dict() for k, v in self.layers.items()},
                "effective": self.effective.to_dict()}

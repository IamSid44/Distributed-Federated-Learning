"""Round timing and participation rules, shared by the emulator and the real coordinator.

    Deadline T: fixed, or adaptive = clamp(mult * median of recent round times, min_s, cap_s).
    At T: commit if accepted >= K.
          Otherwise extend once by T * extension_frac; at the new deadline commit if >= K,
          else ABORT (the round reopens under a new round_id with a fresh cohort).
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Outcome(StrEnum):
    COMMIT = "commit"
    ABORT = "abort"


@dataclass
class RoundDecision:
    outcome: Outcome
    deadline_s: float           # the deadline that was finally applied
    extended: bool
    accepted: list[str]
    late: list[str]             # arrived after the final deadline: REJECTED_LATE


@dataclass
class DeadlinePolicy:
    cfg: dict[str, Any]
    history: deque[float] = field(default_factory=lambda: deque(maxlen=64))

    def deadline(self) -> float:
        c = self.cfg
        if c["policy"] == "fixed":
            return float(c["fixed_s"])
        if not self.history:  # adaptive, first round: be generous
            return float(c["cap_s"])
        recent = list(self.history)[-int(c["window"]):]
        t = float(c["mult"]) * statistics.median(recent)
        return min(max(t, float(c["min_s"])), float(c["cap_s"]))

    def observe(self, client_round_times: list[float]) -> None:
        """Feed the median client completion time of a finished round."""
        if client_round_times:
            self.history.append(statistics.median(client_round_times))

    def decide(self, arrivals: dict[str, float], k: int) -> RoundDecision:
        """Apply deadline, single extension and minimum participation K.

        `arrivals` maps client_id to its arrival time in seconds since round open
        (math.inf for a client that never arrives).
        """
        t = self.deadline()
        on_time = sorted(c for c, a in arrivals.items() if a <= t)
        extended = False
        if len(on_time) < k:
            extended = True
            t = t * (1.0 + float(self.cfg["extension_frac"]))
            on_time = sorted(c for c, a in arrivals.items() if a <= t)
        late = sorted(c for c, a in arrivals.items() if a > t and math.isfinite(a))
        outcome = Outcome.COMMIT if len(on_time) >= k else Outcome.ABORT
        return RoundDecision(outcome, t, extended, on_time, late)


def cohort_size(cfg_round: dict[str, Any], n_alive: int) -> int:
    if cfg_round.get("cohort_size"):
        return min(int(cfg_round["cohort_size"]), n_alive)
    over = float(cfg_round.get("over_selection", 1.0))
    if over > 1.0:
        return min(math.ceil(over * int(cfg_round["min_participants"])), n_alive)
    return n_alive

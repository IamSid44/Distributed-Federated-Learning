"""Prometheus metrics derived from the collector's LiveState.

    m = Metrics()                 # own registry, so tests can build several
    start_http_server(9100, m)    # False (and a no-op) if prometheus_client is missing
    m.update(state)               # after every event; counters advance by the delta since last time
    m.render()                    # text exposition, for mounting /metrics in another server

Without prometheus_client (the `dash` extra) every method is a no-op and `available` is False.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    import prometheus_client as prom
except ImportError:  # optional dependency
    prom = None

log = logging.getLogger("dfl.obs.metrics")
ROUND_BUCKETS = (1, 2, 5, 10, 20, 30, 60, 120, 300, 600)


class Metrics:
    def __init__(self, registry: Any = None):
        self.available = prom is not None
        if not self.available:
            return
        self.registry = registry or prom.CollectorRegistry()
        r = self.registry
        self.committed = prom.Counter("dfl_round_committed_total", "Rounds committed", registry=r)
        self.aborted = prom.Counter("dfl_round_aborted_total", "Rounds aborted", registry=r)
        self.term = prom.Gauge("dfl_raft_term", "Highest Raft term observed", registry=r)
        self.commit_index = prom.Gauge("dfl_raft_commit_index", "Highest applied log index observed", registry=r)
        self.leader_changes = prom.Counter("dfl_leader_changes_total",
                                           "Leaderships observed (distinct term, leader pairs)", registry=r)
        self.leaderless = prom.Gauge("dfl_leaderless_seconds", "Time since the cluster lost its leader (0: has one)",
                                     registry=r)
        self.submits = prom.Counter("dfl_submit_status_total", "Update submissions by outcome", ["status"],
                                    registry=r)
        self.round_s = prom.Histogram("dfl_round_seconds", "Round duration, open to close", buckets=ROUND_BUCKETS,
                                      registry=r)
        self.violations = prom.Counter("dfl_checker_violation_total", "Live checker violations", ["check"],
                                       registry=r)
        self.check_ok = prom.Gauge("dfl_checker_status", "1 pass, 0 fail, -1 inconclusive or n/a", ["check"],
                                   registry=r)
        self.fault_active = prom.Gauge("dfl_fault_active", "Chaos faults active now", ["kind"], registry=r)
        self.accuracy = prom.Gauge("dfl_test_accuracy", "Latest test accuracy", registry=r)
        self.events = prom.Counter("dfl_events_total", "Events ingested", ["stream"], registry=r)
        self.dropped = prom.Gauge("dfl_events_dropped", "Records emitters reported dropped", registry=r)
        self._seen: dict[str, Any] = {"committed": 0, "aborted": 0, "elections": 0, "durations": 0,
                                      "submits": {}, "violations": {}, "streams": {}}
        self._fault_kinds: set[str] = set()

    @staticmethod
    def _advance(counter, seen: dict, key: str, value: int) -> None:
        d = value - seen.get(key, 0)
        if d > 0:
            counter.inc(d)
            seen[key] = value

    def update(self, state) -> None:
        if not self.available:
            return
        lv, s = state.live, self._seen
        self._advance(self.committed, s, "committed", len(lv.commits))
        self._advance(self.aborted, s, "aborted", len(lv.aborts))
        self._advance(self.leader_changes, s, "elections", lv.elections)
        for st, n in state.submit_status.items():
            self._advance(self.submits.labels(status=st), s["submits"], st, n)
        for st, n in state.stream_counts.items():
            self._advance(self.events.labels(stream=st), s["streams"], st, n)
        for _rid, secs in state.round_durations[s["durations"]:]:
            self.round_s.observe(secs)
        s["durations"] = len(state.round_durations)
        now = state.now()
        self.term.set(max([lv.max_term] + [n["term"] or 0 for n in state.nodes.values() if n["kind"] == "coord"]))
        self.commit_index.set(state.commit_index)
        self.leaderless.set(now - lv.leaderless_since if lv.leaderless_since is not None else 0.0)
        self.dropped.set(sum(state.checks.drops.values()))
        active: dict[str, int] = {}
        for f in lv.active_faults(now):
            active[f.kind] = active.get(f.kind, 0) + 1
        self._fault_kinds |= set(active)
        for k in self._fault_kinds:
            self.fault_active.labels(kind=k).set(active.get(k, 0))
        if state.accuracy:
            self.accuracy.set(float(state.accuracy[-1]["test_acc"]))
        for name, r in state.check_results().items():
            self._advance(self.violations.labels(check=name), s["violations"], name, r["violations"])
            self.check_ok.labels(check=name).set({"pass": 1, "fail": 0}.get(r["status"], -1))

    def render(self) -> bytes:
        return prom.generate_latest(self.registry) if self.available else b""


def start_http_server(port: int, metrics: Metrics, addr: str = "0.0.0.0") -> bool:
    """Serve `metrics` on http://addr:port/metrics from a daemon thread. False if unavailable."""
    if not metrics.available:
        log.warning("prometheus_client not installed (pip install -e .[dash]); metrics disabled")
        return False
    prom.start_http_server(port, addr=addr, registry=metrics.registry)
    return True

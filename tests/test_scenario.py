"""Chaos scenarios: parsing, validation and deterministic scheduling; target resolution."""

import asyncio
from pathlib import Path

import pytest

from dfl.chaos import scenario as S
from dfl.chaos.engine import Engine

ROOT = Path(__file__).resolve().parents[1]

DOC = {
    "name": "t", "seed": 5, "baseline": {"delay_ms": 2},
    "failpoints": [{"round": 1, "point": "after_open"}],
    "timeline": [
        {"at": 10, "jitter": 2, "action": "kill", "target": "leader", "restart_after": "never"},
        {"every": 7, "start": 3, "until": 40, "jitter": 1.5, "action": "pause", "target": "follower", "for": 2},
        {"every_rounds": 3, "start_round": 2, "count": 3, "action": "netem", "src": "random_client",
         "params": {"delay_ms": 50}, "for": 5},
        {"at_round": 4, "action": "partition", "target": "node:h1", "mode": "reject", "for": 3},
        {"at": 50, "action": "heal"},
    ],
}


def test_parse_fields():
    sc = S.parse(DOC)
    assert sc.seed == 5 and sc.baseline.delay_ms == 2 and sc.failpoints == DOC["failpoints"]
    kill, pause, netem, part, heal = sc.events
    assert kill.restart_after == -1.0 and kill.at == 10
    assert pause.duration == 2 and pause.every == 7
    assert netem.round_based and netem.params == {"delay_ms": 50}
    assert part.mode == "reject" and part.at_round == 4
    assert heal.action == "heal"


@pytest.mark.parametrize("bad", [
    {"action": "explode", "at": 1},
    {"action": "kill", "at": 1},                                     # no target
    {"action": "kill", "target": "leader"},                          # no trigger
    {"action": "kill", "target": "leader", "at": 1, "every": 2},     # two triggers
    {"action": "kill", "target": "boss", "at": 1},
    {"action": "netem", "at": 1},                                    # no params
    {"action": "netem", "at": 1, "params": {"delay": 3}},
    {"action": "partition", "at": 1, "target": "leader", "mode": "drop"},
    {"action": "pause", "at": 1, "target": "leader", "fro": 3},      # typo'd key
])
def test_rejects_bad_events(bad):
    with pytest.raises(ValueError):
        S.parse({"timeline": [bad]})


def test_schedule_is_deterministic_and_seeded():
    a, b = S.schedule(S.parse(DOC), 100), S.schedule(S.parse(DOC), 100)
    assert a == b
    other = S.schedule(S.parse({**DOC, "seed": 6}), 100)
    assert [f.t for f in other] != [f.t for f in a]
    assert [(f.index, f.k) for f in other] == [(f.index, f.k) for f in a]  # same firings, other jitter
    pause = [f for f in a if f.index == 1]
    assert len(pause) == 6 and all(3 <= f.t <= 40 for f in pause)
    assert all(abs(f.t - (3 + 7 * f.k)) <= 1.5 for f in pause)
    assert [f.t for f in a] == sorted(f.t for f in a)
    assert {f.index for f in a} == {0, 1, 4}  # round-based events are not on the clock


def test_round_firings():
    sc = S.parse(DOC)
    fired = []
    prev = -1
    for r in [0, 1, 2, 4, 5, 8, 11, 14]:  # rounds as a poller sees them (some skipped)
        fired += [(int(f.t), f.index, f.k) for f in S.round_firings(sc, prev, r)]
        prev = r
    assert (4, 3, 0) in fired
    assert [x for x in fired if x[1] == 2] == [(2, 2, 0), (5, 2, 1), (8, 2, 2)]  # count: 3


def test_example_scenarios_parse():
    files = sorted((ROOT / "experiments" / "chaos").glob("*.yaml"))
    assert {f.stem for f in files} >= {"leader_kill", "partition_leader", "slow_links", "client_churn",
                                        "mixed_200"}
    for f in files:
        sc = S.load(f)
        assert sc.events, f
        S.schedule(sc, 3600)


class FakeCluster:
    """Just enough of dfl.chaos.control.Cluster for target resolution."""

    def __init__(self):
        self.host_of = {"coord_r0": "h0", "coord_r1": "h1", "coord_r2": "h2", "blob1": "h3", "blob2": "h4",
                        "client0": "h3", "client1": "h4", "client2": "h3"}
        self.role_of = {n: ("coord" if n.startswith("coord") else n.rstrip("0123456789")) for n in self.host_of}
        self.hosts = ["h0", "h1", "h2", "h3", "h4"]
        self.links = []

    def procs(self, role=None, host=None):
        return sorted(n for n, r in self.role_of.items()
                      if (role is None or r == role) and (host is None or self.host_of[n] == host))

    async def proc_views(self):
        return {n: {"state": "exited" if n == "client1" else "running"} for n in self.host_of}

    def link_ports(self, src_hosts, dst_names):
        out = {}
        for host, ln in self.links:
            if (src_hosts is None or host in src_hosts) and (dst_names is None or ln["dst_name"] in dst_names):
                out.setdefault(host, []).append(ln["listen_port"])
        return out


def test_resolve_targets_deterministic():
    eng = Engine({}, S.parse({"seed": 1, "timeline": []}), cluster=FakeCluster())

    def res(sel, k=0, leader="coord_r1"):
        return asyncio.run(eng.resolve(sel, S.rand(1, "target", 0, k), {}, leader))

    assert res("leader") == ["coord_r1"] and res("leader", leader=None) == []
    assert res("follower") in (["coord_r0"], ["coord_r2"]) and res("follower") == res("follower")
    assert res("followers") == ["coord_r0", "coord_r2"]
    assert res("random_client") in (["client0"], ["client2"])  # client1 is not running
    assert res("node:h3") == ["blob1", "client0", "client2"]
    assert res("proc:blob2") == ["blob2"] and res("proc:nope") == []
    assert res("role:blob") == ["blob1", "blob2"]


def test_isolate_cuts_both_directions():
    c = FakeCluster()
    c.links = [("h0", {"listen_port": 1, "dst_name": "coord_r1"}),   # out of h0
               ("h1", {"listen_port": 2, "dst_name": "coord_r0"}),   # into h0
               ("h1", {"listen_port": 3, "dst_name": "coord_r2"}),   # unrelated
               ("h3", {"listen_port": 4, "dst_name": "coord_r0"})]   # into h0
    eng = Engine({}, S.parse({"timeline": []}), cluster=c)
    ports, degraded = eng.isolate(["coord_r0"])
    assert not degraded and ports == {"h1": [2], "h3": [4], "h0": [1]}
    c.hosts = ["h0"]
    for n in c.host_of:
        c.host_of[n] = "h0"
    ports, degraded = eng.isolate(["coord_r0"])
    assert degraded and ports == {"h1": [2], "h3": [4]}  # single host: only links into the target


class RecordingCluster(FakeCluster):
    """FakeCluster that also answers the agent and coordinator calls the engine makes."""

    def __init__(self):
        super().__init__()
        self.links = [("h3", {"listen_port": 9, "dst_name": "coord_r1"})]
        self.calls = []

    async def coord_status(self):
        return {}

    async def leader(self, st=None):
        return "coord_r1", {"term": 4}

    async def call_proc(self, name, op, **kw):
        self.calls.append((op, name))
        return {"ok": True}

    async def set_rule(self, ports, key, rule):
        self.calls.append(("set_rule", key))
        return sum(len(p) for p in ports.values())

    async def clear_rule(self, ports, key):
        self.calls.append(("clear_rule", key))

    async def proc_views(self):
        return {"coord_r1": {"state": "down"}, "client0": {"state": "paused"}}


def test_engine_fault_lifecycle_start_end():
    from dfl.obs import emit

    plan = {"nodes": [{"procs": [{"name": "coord_r1", "restart": {"policy": "on_crash", "delay_s": 0.05}}]}]}
    c = RecordingCluster()
    eng = Engine(plan, S.parse({"timeline": []}), cluster=c)
    ev = lambda d: S.parse_event(d, 0, {"at": 0})  # noqa: E731

    async def go():
        await eng.fire(ev({"action": "pause", "target": "leader", "for": 0.05}), 0)          # f0
        await eng.fire(ev({"action": "kill", "target": "leader"}), 0)                        # f1: policy, 0.05 s
        await eng.fire(ev({"action": "kill", "target": "leader", "restart_after": "never"}), 0)  # f2: held
        await eng.fire(ev({"action": "netem", "src": "node:h3", "dst": "leader", "params": {"delay_ms": 5},
                           "for": 10}), 0)                                                     # f3
        await asyncio.sleep(0.2)
        assert set(eng.open) == {"f2", "f3"}
        await eng.fire(ev({"action": "restart", "target": "leader"}), 0)                      # f4 ends f2
        await eng.fire(ev({"action": "heal"}), 0)                                             # f5 ends f3

    try:
        asyncio.run(go())
    finally:
        emit.reset()
    recs = eng.records
    phases = {(r["fault_id"], r["phase"]) for r in recs}
    for f in ("f0", "f1", "f2", "f3", "f4", "f5"):
        assert (f, "start") in phases and (f, "end") in phases, f
    starts = {r["fault_id"]: r for r in recs if r["phase"] == "start"}
    ends = {r["fault_id"]: r for r in recs if r["phase"] == "end"}
    assert starts["f1"]["target"] == "coord_r1" and starts["f1"]["selector"] == "leader"
    assert starts["f1"]["nodes"] == ["h1"] and starts["f0"]["for_s"] == 0.05
    assert ends["f2"]["ended_by"] == "f4" and ends["f3"]["ended_by"] == "f5" and "ended_by" not in ends["f0"]
    assert starts["f3"]["n_links"] == 1 and starts["f3"]["target"] == "coord_r1"
    assert ("resume", "coord_r1") in c.calls and ("start", "coord_r1") in c.calls  # heal: down -> start
    assert ("resume", "client0") in c.calls and not eng.open

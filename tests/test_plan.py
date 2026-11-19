"""Planner role assignment and links for 1, 3, 7 and 8 hosts; a light agent round trip."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from dfl.config import load_config
from dfl.deploy import plan_schema
from dfl.deploy.plan import assign_roles, build, port_base

ROOT = Path(__file__).resolve().parents[1]
CFG = str(ROOT / "experiments" / "e1" / "iid.yaml")


def _plan(hosts, n=8, replicas=3, **kw):
    return build(CFG, hosts, [f"clients.n={n}", "round.min_participants=2"], replicas=replicas, jobid=1234,
                 local_root="/tmp/u/dfl/1234/x", runs_root="/shared/runs", python="py", stamp="S", **kw)


def test_roles_1_3_7_8_hosts():
    r1 = assign_roles(["a"], 3, 4)
    assert r1 == {"a": ["blob1", "blob2", "coord_r0", "coord_r1", "coord_r2", "client0", "client1", "client2",
                        "client3"]}
    r3 = assign_roles(["h0", "h1", "h2"], 3, 4)
    assert r3["h0"] == ["blob1", "coord_r0", "client0", "client3"]
    assert r3["h1"] == ["blob2", "coord_r1", "client1"] and r3["h2"] == ["coord_r2", "client2"]
    h7 = [f"h{i}" for i in range(7)]
    r7 = assign_roles(h7, 3, 10)
    assert [r7[f"h{i}"] for i in range(3)] == [["coord_r0"], ["coord_r1"], ["coord_r2"]]
    assert r7["h3"] == ["blob1", "client0", "client4", "client8"]
    assert r7["h4"] == ["blob2", "client1", "client5", "client9"]
    assert r7["h5"] == ["client2", "client6"] and r7["h6"] == ["client3", "client7"]
    r8 = assign_roles([f"h{i}" for i in range(8)], 3, 5)
    assert r8["h7"] == ["client4"] and r8["h3"] == ["blob1", "client0"]
    assert assign_roles(["a", "b"], 0, 1) == {"a": ["blob2", "coordinator", "client0"], "b": ["blob1"]}


@pytest.mark.parametrize("n_hosts", [1, 3, 7, 8])
def test_plan_valid_and_routes_cover_every_dial(n_hosts):
    hosts = [f"node{i:02d}" for i in range(n_hosts)]
    plan = _plan(hosts)
    plan_schema.validate(plan)
    b = port_base(1234)
    assert b == 20000 + (1234 % 400) * 100
    ep = plan["endpoints"]
    assert ep["coord_r0"] == {"client": f"{hosts[0]}:{b}", "raft": f"{hosts[0]}:{b + 3}"}
    assert all(n["agent_port"] == b + 10 for n in plan["nodes"])  # distinct machines: same port
    by_host = {n["host"]: n for n in plan["nodes"]}
    coords = [f"coord_r{i}" for i in range(3)]
    for n in plan["nodes"]:
        names = {p["name"] for p in n["procs"]}
        needed = set()
        if any(x.startswith("client") for x in names):
            needed |= {ep[c]["client"] for c in coords} | {ep["blob1"]["blob"], ep["blob2"]["blob"]}
        for c in names & set(coords):
            needed |= {ep[o]["raft"] for o in coords if o != c} | {ep["blob1"]["blob"], ep["blob2"]["blob"]}
        for bl in names & {"blob1", "blob2"}:
            needed.add(ep["blob2" if bl == "blob1" else "blob1"]["blob"])
        table = plan["routes"].get(n["host"], {})
        assert set(table) == needed
        ports = {ln["listen_port"]: ln for ln in by_host[n["host"]]["links"]}
        for logical, phys in table.items():
            ln = ports[int(phys.rpartition(":")[2])]
            assert phys.startswith("127.0.0.1:") and ln["upstream"] == logical
    # every process hashes the same config: identical overrides everywhere
    argvs = [p["argv"] for n in plan["nodes"] for p in n["procs"] if p["role"] in ("coord", "client")]
    tails = {tuple(a[a.index("--config"):]) for a in argvs}
    assert len(tails) == 1
    cfg = load_config(plan["meta"]["config"], plan["meta"]["overrides"])
    assert cfg["deploy"]["state_dir"] == "/tmp/u/dfl/1234/x/state" and cfg["name"].endswith("_deploy")
    assert [r["raft"] for r in cfg["deploy"]["replicas"]] == [ep[c]["raft"] for c in coords]
    assert plan["shared_root"] == f"/shared/runs/{plan['run_id']}"
    restart = {p["role"]: p["restart"]["policy"] for n in plan["nodes"] for p in n["procs"]}
    assert restart == {"coord": "on_crash", "blob": "on_crash", "client": "never"}


def test_loopback_plan_has_unique_ports_and_scenario_failpoints(tmp_path):
    sc = tmp_path / "s.yaml"
    sc.write_text("seed: 1\nfailpoints: [{round: 2, point: after_open}]\ntimeline: [{at: 1, action: heal}]\n")
    plan = build(CFG, ["127.0.0.1", "127.0.0.2", "127.0.0.3"], ["clients.n=3"], replicas=3, base=40000,
                 local_root=str(tmp_path / "loc"), runs_root=tmp_path / "runs", scenario=str(sc), stamp="S")
    ports = [n["agent_port"] for n in plan["nodes"]] + [ln["listen_port"] for n in plan["nodes"] for ln in n["links"]]
    assert len(ports) == len(set(ports)) and all(40000 <= p < 40100 for p in ports)
    cfg = load_config(plan["meta"]["config"], plan["meta"]["overrides"])
    assert cfg["chaos"]["failpoints"] == [{"round": 2, "point": "after_open"}]
    assert cfg["chaos"]["scenario"].endswith("s.yaml")
    single = build(CFG, ["127.0.0.1"], ["clients.n=2", "round.min_participants=2"], replicas=0, base=40000,
                   local_root=str(tmp_path / "l2"), stamp="S")
    assert [p["name"] for p in single["nodes"][0]["procs"]] == ["blob1", "blob2", "coordinator", "client0", "client1"]


def test_agent_supervises_kills_restarts_and_sets_rules(tmp_path):
    """Two `python -c sleep` procs, one link: kill (held), restart, status, rules, shutdown."""
    from dfl.chaos.control import request
    from dfl.deploy.agent import Agent

    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    quick = [sys.executable, "-c", "import sys; sys.exit(3)"]
    plan = {"run_id": "t", "local_root": str(tmp_path / "loc"), "shared_root": str(tmp_path / "sh"),
            "obs_addr": None, "engine_addr": None, "routes": {"127.0.0.1": {"127.0.0.1:1": "127.0.0.1:0"}},
            "nodes": [{"host": "127.0.0.1", "agent_port": 0, "links": [
                {"listen_port": 0, "upstream": "127.0.0.1:1", "dst_name": "a"}],
                "procs": [{"name": "a", "role": "coord", "argv": sleeper, "env": {"X": "1"},
                           "restart": {"policy": "on_crash", "delay_s": 0.2}},
                          {"name": "b", "role": "client", "argv": quick, "env": {},
                           "restart": {"policy": "never", "delay_s": 0}}]}]}

    async def go():
        ag = Agent(plan, "127.0.0.1", bind="127.0.0.1")
        await ag.start()
        addr = f"127.0.0.1:{ag._server.sockets[0].getsockname()[1]}"
        await asyncio.sleep(1.0)
        st = await request(addr, {"op": "status"})
        states = {p["name"]: p["state"] for p in st["procs"]}
        killed = await request(addr, {"op": "kill", "name": "a", "restart_after": -1})
        held = (await request(addr, {"op": "status"}))["procs"][0]["state"]
        await request(addr, {"op": "restart", "name": "a"})
        starts = (await request(addr, {"op": "status"}))["procs"][0]["starts"]
        await request(addr, {"op": "kill", "name": "a"})           # per policy: on_crash after 0.2 s
        await asyncio.sleep(0.8)
        again = (await request(addr, {"op": "status"}))["procs"][0]
        set_r = await request(addr, {"op": "set_rule", "key": "f1", "rule": {"delay_ms": 5}, "dst_names": ["a"]})
        link = (await request(addr, {"op": "status"}))["links"][0]
        bad = await request(addr, {"op": "kill", "name": "zzz"})
        await request(addr, {"op": "shutdown"})
        return states, killed, held, starts, again, set_r, link, bad, ag

    from dfl.obs import emit

    try:
        states, killed, held, starts, again, set_r, link, bad, ag = asyncio.run(go())
    finally:
        emit.reset()
    assert states == {"a": "running", "b": "exited"}
    assert killed["ok"] and held == "down" and starts == 2
    assert again["state"] == "running" and again["starts"] == 3
    assert set_r["ports"] and link["rules"]["effective"]["delay_ms"] == 5
    assert not bad["ok"]
    routes = json.loads(ag.routes_path.read_text())
    assert routes == plan["routes"]["127.0.0.1"]
    assert all(p.popen.poll() is not None for p in ag.procs.values())
    recs = [json.loads(x) for x in (ag.dir / "obs" / "agent@127.0.0.1.jsonl").read_text().splitlines()]
    events = [r["event"] for r in recs if r["stream"] == "proc"]
    assert events[:2] == ["start", "start"] and {"killed", "restarted", "exit"} <= set(events)
    assert all(r["proc"] == r["name"] for r in recs if r["stream"] == "proc")
    assert any(r["stream"] == "obs" and "sent" in r and "dropped" in r for r in recs)


def _sleeper_plan(tmp_path):
    pidfile = tmp_path / "child.pid"
    code = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(120)"
    plan = {"run_id": "t", "local_root": str(tmp_path / "loc"), "shared_root": str(tmp_path / "sh"),
            "obs_addr": None, "engine_addr": None, "routes": {},
            "nodes": [{"host": "127.0.0.1", "agent_port": 0, "links": [],
                       "procs": [{"name": "s", "role": "client", "argv": [sys.executable, "-c", code, str(pidfile)],
                                  "env": {}, "restart": {"policy": "never", "delay_s": 0}}]}]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path, pidfile


def _wait(pred, timeout):
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.2)
    return False


def _real_pid(pidfile):
    assert _wait(lambda: pidfile.exists() and pidfile.read_text().strip(), 20), "child never started"
    return int(pidfile.read_text())


def test_agent_children_die_when_parent_dies(tmp_path):
    """--parent-pid watchdog: kill the parent, the agent shuts down and its children exit."""
    import subprocess

    from dfl.deploy.agent import hard_kill, pid_alive

    path, pidfile = _sleeper_plan(tmp_path)
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    agent = subprocess.Popen([sys.executable, "-m", "dfl.deploy.agent", "--plan", str(path), "--host", "127.0.0.1",
                              "--parent-pid", str(parent.pid)], cwd=ROOT,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        child = _real_pid(pidfile)
        assert pid_alive(child)
        parent.kill()
        parent.wait()
        assert _wait(lambda: not pid_alive(child), 15), "child outlived its agent's parent"
        assert _wait(lambda: agent.poll() is not None, 15)
    finally:
        for p in (parent, agent):
            if p.poll() is None:
                hard_kill(p)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object")
def test_windows_job_kills_tree_when_owner_is_killed(tmp_path):
    """An owner that spawns the agent with dfl.deploy.agent.spawn dies hard (TerminateProcess, no
    cleanup, no --parent-pid): the kill-on-close job takes the agent and its children down."""
    import subprocess

    from dfl.deploy.agent import hard_kill, pid_alive

    path, pidfile = _sleeper_plan(tmp_path)
    owner_code = ("import sys, time; from dfl.deploy.agent import spawn; "
                  "spawn([sys.executable, '-m', 'dfl.deploy.agent', '--plan', sys.argv[1], '--host', '127.0.0.1'],"
                  " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(120)")
    owner = subprocess.Popen([sys.executable, "-c", "import subprocess; " + owner_code, str(path)], cwd=ROOT)
    try:
        child = _real_pid(pidfile)
        assert pid_alive(child)
        owner.kill()  # TerminateProcess of the owner only
        owner.wait()
        assert _wait(lambda: not pid_alive(child), 10), "child outlived the owner's job"
    finally:
        if owner.poll() is None:
            hard_kill(owner)


def test_agent_reads_coordinator_phase_events(tmp_path):
    """Agent op `events` (the chaos engine's at_phase source): complete lines only, from a byte offset."""
    import asyncio as aio

    from dfl.deploy.agent import Agent, coord_run_dirs, read_events

    plan = build(CFG, ["127.0.0.1"], ["clients.n=2", "round.min_participants=2"], replicas=3, base=40000,
                 local_root=str(tmp_path / "loc"), runs_root=tmp_path / "runs", stamp="S")
    dirs = coord_run_dirs(plan, "127.0.0.1")
    assert dirs == [tmp_path / "loc" / "run"]
    dirs[0].mkdir(parents=True)
    f = dirs[0] / "coordinator_events.jsonl"
    rows = [{"event": "became_leader", "node": "r0"}, {"event": "phase", "round_id": 1, "point": "after_open"}]
    f.write_bytes(b"".join(json.dumps(r).encode() + b"\r\n" for r in rows) + b'{"event": "pha')
    pos, got = read_events(f, 0, ["phase"])
    assert got == rows[1:] and pos == len(f.read_bytes()) - len(b'{"event": "pha')
    assert read_events(f, pos) == (pos, [])  # the torn line waits
    agent = Agent(plan, "127.0.0.1")
    r = aio.run(agent.handle({"op": "events", "pos": None, "kinds": None}))
    assert r["ok"] and r["events"] == rows and r["pos"] == {dirs[0].as_posix(): pos}
    r = aio.run(agent.handle({"op": "events", "pos": r["pos"]}))
    assert r["events"] == []


def test_lan_plan_is_portable_and_prints_every_machine():
    from dfl.deploy.lan import commands, make_plan

    hosts = ["192.168.1.10", "192.168.1.11", "192.168.1.12"]
    plan = make_plan("experiments/e1/iid.yaml", hosts, ["clients.n=5"], scenario="experiments/chaos/smoke.yaml",
                     stamp="S")
    root = str(ROOT)
    for n in plan["nodes"]:
        assert n["agent_port"] == 21010
        for p in n["procs"]:
            assert not any(root in a or root.replace("\\", "/") in a for a in p["argv"]), p["argv"]
            if p["role"] in ("coord", "client"):
                assert p["argv"][0] == "python" and "experiments/e1/iid.yaml" in p["argv"]
    assert plan["local_root"] == "runs/_procs/lan_S" and plan["shared_root"] == f"runs/{plan['run_id']}"
    assert plan["meta"]["roles"]["192.168.1.12"] == ["coord_r2", "client2"]
    cfg = load_config(plan["meta"]["config"], plan["meta"]["overrides"])
    assert cfg["chaos"]["failpoints"] == [{"round": 2, "point": "after_aggregated"}]
    text = "\n".join(commands(plan, "runs/_plans/x.json", "experiments/chaos/smoke.yaml"))
    for h in hosts:
        assert f"python -m dfl.deploy.agent --plan runs/_plans/x.json --host {h}" in text
    assert "python -m dfl.deploy.slurm drive --plan runs/_plans/x.json --scenario experiments/chaos/smoke.yaml" in text


def test_local_launch_dirs_differ_for_launches_in_the_same_second():
    from dfl.deploy.local import proc_dir_name

    a = proc_dir_name("20261118-154358")
    assert a.startswith("20261118-154358-") and str(os.getpid()) in a
    assert a != "20261118-154358"  # two jobs starting together on a shared FS used to share one directory

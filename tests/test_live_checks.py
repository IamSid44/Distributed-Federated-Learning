"""Live checkers on synthetic event streams: each check must flag the violation it exists for,
pass a clean stream, and turn inconclusive when an emitter reports drops. Plus TCP ingestion
through dfl.obs.emit, subscriptions, Prometheus metrics, and replay of a synthetic run dir."""

import asyncio
import json

import pytest
import yaml

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from dfl.obs import emit  # noqa: E402
from dfl.obs.collector import Collector, LiveState, load_run, status_addrs_from_plan  # noqa: E402
from dfl.obs.live_checks import FAIL, INCONCLUSIVE, NA, PASS, Limits, LiveChecks, compare_with_post  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402

H, M = "a" * 64, "b" * 64
REPLICAS = ("r0", "r1", "r2")


def ev(stream, ts, node="r0", **kw):
    return {"stream": stream, "ts": float(ts), "node": node, **kw}


def clean_round(rid=0, t0=0.0, clients=("c0", "c1", "c2"), model=M, idx0=1, deadline_s=10.0, secagg=False):
    """One plain round: open, three accepts, aggregate, commit, applied on three replicas."""
    out = [ev("raft", t0, "r0", role="leader", term=1, leader="r0")]
    dl = int((t0 + deadline_s) * 1000)
    entries = [("open", "keys" if secagg else "collecting")] + [("accept", "collecting")] * len(clients) + \
        [("aggregated", "aggregated"), ("committed", "committed")]
    for i, (kind, phase) in enumerate(entries):
        for n in REPLICAS:
            out.append(ev("applied", t0 + 1 + i, n, index=idx0 + i, kind=kind, round=rid, ok=True,
                          model_hash=model if kind == "committed" else H, deadline=dl, phase=phase))
        if kind == "accept":
            c = clients[i - 1]
            out.append(ev("audit", t0 + 1 + i, "r0", t=t0 + 1 + i, round_id=rid, client_id=c, status="ACCEPTED",
                          term=1, fence_term=1))
    out.append(ev("coord", t0 + 1 + len(entries), "r0", event="round_committed", round_id=rid, term=1))
    out.append(ev("metrics", t0 + 1 + len(entries), "r0", round_id=rid, outcome="commit",
                  contributing=len(clients), accepted=len(clients), test_acc=0.5 + rid / 10, round_time_s=6.0))
    return out


def run(events, **kw):
    ch = LiveChecks(**{"k": 3, "replicas": 3, **kw})
    for e in events:
        ch.observe(e)
    return ch.results()


def status(res, name):
    return res[name]["status"]


def test_clean_stream_passes():
    res = run(clean_round(0) + clean_round(1, t0=20.0, idx0=7, model="c" * 64))
    for name in ("L-C1", "L-C2", "L-C4", "L-C5", "L-C6", "L-leaderless", "L-commit-gap", "L-abort-rate"):
        assert status(res, name) == PASS, res[name]
    assert status(res, "L-C7") == NA and status(res, "L-C9") == NA and status(res, "L-recovery") == NA


def test_c1_two_leaders_one_term():
    bad = clean_round() + [ev("coord", 30, "r2", event="became_leader", term=1)]
    assert status(run(bad), "L-C1") == FAIL
    ok = clean_round() + [ev("raft", 30, "r2", role="leader", term=2)]
    assert status(run(ok), "L-C1") == PASS


def test_c2_duplicate_accept():
    bad = clean_round() + [ev("audit", 5, t=5, round_id=0, client_id="c0", status="ACCEPTED", term=1, fence_term=1)]
    res = run(bad)
    assert status(res, "L-C2") == FAIL and res["L-C2"]["violations"] == 1
    dup_ack = clean_round() + [ev("audit", 5, t=5, round_id=0, client_id="c0", status="DUPLICATE")]
    assert status(run(dup_ack), "L-C2") == PASS


def test_c4_hash_mismatch_across_replicas():
    bad = clean_round()
    for e in bad:
        if e["stream"] == "applied" and e["kind"] == "committed" and e["node"] == "r2":
            e["model_hash"] = "f" * 64
    res = run(bad)
    assert status(res, "L-C4") == FAIL and res["L-C4"]["evidence"][0]["round"] == 0
    one = [e for e in clean_round() if e["stream"] != "applied" or e["node"] == "r0"]
    assert status(run(one), "L-C4") == INCONCLUSIVE   # three replicas expected, one seen
    assert status(run(one, replicas=1), "L-C4") == NA


def test_c5_late_accept_and_deadline_extension():
    late = clean_round() + [ev("audit", 12, t=12.0, round_id=0, client_id="c9", status="ACCEPTED", term=1,
                               fence_term=1)]
    assert status(run(late), "L-C5") == FAIL
    # the deadline was extended (a later applied event): the same accept is on time
    ext = late + [ev("applied", 13, "r1", index=99, kind="extend", round=0, ok=True, deadline=15_000)]
    assert status(run(ext), "L-C5") == PASS
    assert status(run(late, skew_ms=5000), "L-C5") == PASS
    stale = clean_round() + [ev("audit", 5, t=5, round_id=0, client_id="c8", status="ACCEPTED", term=2,
                                fence_term=1)]
    assert status(run(stale), "L-C5") == FAIL
    # an accept for a round whose deadline is unknown
    unknown = [ev("audit", 5, t=5, round_id=4, client_id="c0", status="ACCEPTED", term=1, fence_term=1)]
    assert status(run(unknown), "L-C5") == INCONCLUSIVE


def test_c6_too_few_inputs():
    few = clean_round(clients=("c0", "c1"))
    res = run(few)
    assert status(res, "L-C6") == FAIL and res["L-C6"]["evidence"][0]["inputs"] == 2
    # no metrics row: a plain round's inputs are counted from its applied accept entries
    no_rows = [e for e in few if e["stream"] != "metrics"]
    assert status(run(no_rows), "L-C6") == FAIL
    assert status(run([e for e in clean_round() if e["stream"] != "metrics"]), "L-C6") == PASS
    assert status(run(clean_round(), k=None), "L-C6") == INCONCLUSIVE


def test_c7_double_reveal():
    base = clean_round(secagg=True)
    fine = base + [ev("client", 9, "c0", kind="reveal", client_id="c0", round_id=0, b=["c0", "c1"], s=["c2"]),
                   ev("client", 9.5, "c0", kind="reveal", client_id="c0", round_id=0, b=["c0", "c1"], s=["c2"])]
    assert status(run(fine), "L-C7") == PASS
    leak = fine + [ev("client", 10, "c0", kind="reveal", client_id="c0", round_id=0, b=["c2"], s=[])]
    res = run(leak)
    assert status(res, "L-C7") == FAIL and res["L-C7"]["evidence"][0]["peer"] == "c2"


def test_c9_unmask_before_survivors():
    surv = [ev("applied", 8, n, index=7, kind="survivors", round=0, ok=True, group=0, phase="survivors_committed")
            for n in REPLICAS]
    ok = surv + [ev("coord", 9, event="unmask_request_sent", round_id=0, group=0, applied_index=7)]
    assert status(run(ok), "L-C9") == PASS
    early = surv + [ev("coord", 9, event="unmask_request_sent", round_id=0, group=0, applied_index=6)]
    assert status(run(early), "L-C9") == FAIL
    # request seen before the survivors entry: pending, then decided when it arrives
    pending = [ev("coord", 7, event="unmask_request_sent", round_id=0, group=0, applied_index=6)]
    assert status(run(pending), "L-C9") == INCONCLUSIVE
    assert status(run(pending + surv), "L-C9") == FAIL


def test_drop_counter_makes_pass_inconclusive_but_not_fail():
    res = run(clean_round() + [ev("obs", 30, "r0", dropped=3, sent=100)])
    assert status(res, "L-C1") == INCONCLUSIVE and "dropped" in res["L-C1"]["detail"]
    # a client's drops only affect the client-event check
    res = run(clean_round(secagg=True) + [ev("client", 9, "c0", kind="round", client_id="c0", round_id=0),
                                          ev("obs", 30, "c0", dropped=1)])
    assert status(res, "L-C1") == PASS and status(res, "L-C7") == INCONCLUSIVE
    bad = clean_round() + [ev("coord", 30, "r2", event="became_leader", term=1), ev("obs", 31, "r0", dropped=3)]
    assert status(run(bad), "L-C1") == FAIL


def test_liveness_leaderless_and_recovery():
    s = clean_round(0)
    s += [ev("chaos", 20, "engine", action="kill", target="proc:coord_r0"),
          ev("raft", 22.5, "r1", role="leader", term=2)]
    s += [e for e in clean_round(1, t0=30, idx0=7, model="c" * 64) if e["stream"] != "raft"]
    res = run(s)
    lv = res["L-leaderless"]
    assert lv["status"] == PASS and lv["value"] == pytest.approx(2.5)
    rec = res["L-recovery"]
    assert rec["status"] == PASS and rec["value"] == pytest.approx(36 - 20)  # round 1 commits at t=36
    assert status(run(s, limits=Limits(leaderless_s=1)), "L-leaderless") == FAIL
    # a partition that is still active: recovery is not judged yet
    part = clean_round() + [ev("chaos", 20, "engine", action="partition", target="r0", fault_id="p1")]
    assert status(run(part), "L-recovery") == INCONCLUSIVE
    healed = part + [ev("chaos", 25, "engine", action="heal", fault_id="p1")]
    ch = LiveChecks(k=3, replicas=3)
    for e in healed:
        ch.observe(e)
    assert ch.live.faults["p1"].end == 25 and not ch.live.active_faults(26)


def test_abort_rate():
    s = clean_round(0) + [ev("metrics", 30, round_id=1, outcome="abort"), ev("metrics", 40, round_id=2,
                                                                                outcome="abort")]
    res = run(s)
    assert status(res, "L-abort-rate") == FAIL and res["L-abort-rate"]["value"] == pytest.approx(2 / 3)


def test_live_state_and_subscribe():
    async def go():
        col = Collector(LiveState(LiveChecks(k=3, replicas=3), clock="event"), sub_queue=4)
        sub = col.subscribe()
        first = await sub.__anext__()
        assert first["type"] == "snapshot" and first["seq"] == 0
        events = clean_round()
        for e in events[:3]:
            col.ingest(e)
        d = await sub.__anext__()
        assert d["type"] == "diff" and d["seq"] == 1 and d["set"]["cluster"]["leader"] == "r0"
        for e in events[3:]:  # overflow the 4-slot queue: the subscriber gets a fresh snapshot
            col.ingest(e)
        msgs = [await sub.__anext__() for _ in range(col._subs.copy().pop().qsize())]
        assert any(m.get("resync") for m in msgs)
        snap = col.state.snapshot()
        assert snap["cluster"]["committed_rounds"] == 1
        r0 = snap["rounds"]["0"]
        assert r0["outcome"] == "commit" and r0["accepted"] == ["c0", "c1", "c2"]
        assert [p["phase"] for p in r0["timeline"]] == ["collecting", "aggregated", "committed"]
        assert snap["accuracy"][0]["test_acc"] == 0.5
        json.dumps(snap)  # JSON-safe
        await col.close()

    asyncio.run(go())


def test_metrics_counters():
    from dfl.obs.metrics import Metrics

    m = Metrics()
    if not m.available:
        pytest.skip("prometheus_client not installed")
    st = LiveState(LiveChecks(k=3, replicas=3), clock="event")
    for e in clean_round() + [ev("coord", 30, "r2", event="became_leader", term=1)]:
        st.apply(e)
        m.update(st)
    m.update(st)  # idempotent: counters advance by deltas only
    text = m.render().decode()
    assert "dfl_round_committed_total 1.0" in text
    assert 'dfl_submit_status_total{status="ACCEPTED"} 3.0' in text
    assert 'dfl_checker_violation_total{check="L-C1"} 1.0' in text
    assert "dfl_raft_term 1.0" in text and "dfl_round_seconds_count 1.0" in text


@pytest.fixture
def clean_emit(monkeypatch):
    monkeypatch.delenv(emit.ENV_ADDR, raising=False)
    monkeypatch.delenv(emit.ENV_NODE, raising=False)
    emit.reset()
    yield
    emit.reset()


def test_tcp_ingestion_from_emit(clean_emit, monkeypatch):
    async def go():
        col = Collector(LiveState(LiveChecks(k=3, replicas=3), clock="event"))
        port = await col.serve("127.0.0.1", 0)
        monkeypatch.setenv(emit.ENV_ADDR, f"127.0.0.1:{port}")
        emit.configure(node="r0")
        events = clean_round()
        for e in events:
            emit.emit(**{k: v for k, v in e.items() if k != "ts"})  # emit stamps ts and keeps node
        assert await asyncio.to_thread(emit.flush, 5.0)
        for _ in range(200):
            if col.state.seq >= len(events):
                break
            await asyncio.sleep(0.02)
        assert col.state.seq == len(events) and col.connections == 1
        res = col.state.check_results()
        assert res["L-C2"]["status"] == PASS and res["L-C4"]["status"] == PASS
        assert col.state.cluster()["committed_rounds"] == 1
        await col.close()

    asyncio.run(go())


def test_plan_status_addresses():
    reps = "[{id: r0, client: 'h0:2001', raft: 'h0:2002'}, {id: r1, client: 'h1:2001', raft: 'h1:2002'}]"
    plan = {"nodes": [{"host": "h0", "procs": [
        {"name": "coord_r0", "role": "coord", "argv": ["-m", "dfl.coordinator.server", "--node-id", "r0",
                                                       f"deploy.replicas={reps}"]},
        {"name": "client0", "role": "client", "argv": ["x"]}]},
        {"host": "h1", "procs": [{"name": "coord_r1", "role": "coord", "argv": ["--node-id", "r1",
                                                                                f"deploy.replicas={reps}"]}]}]}
    assert status_addrs_from_plan(plan) == {"r0": "h0:2001", "r1": "h1:2001"}


# ---------------------------------------------------------------- replay of a run directory
def _write_run(tmp_path, *, late=False):
    """A finished 2-round plain run with 3 replicas, laid out as dfl.deploy.local leaves it,
    without any emit files: replay must rebuild `applied` events from the Raft logs."""
    from dfl.coordinator.state import RoundStateMachine
    from dfl.raft.core import Entry
    from dfl.raft.storage import FileStorage

    state = tmp_path / "procs" / "state"
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    cfg = {"name": "e5_plain_none_t0_deploy", "seed": 0, "round": {"min_participants": 3},
           "secagg": {"enabled": False}, "aggregation": {"server_lr": 1.0, "name": "fedavg"},
           "deploy": {"state_dir": state.as_posix(), "replicas": [{"id": r} for r in REPLICAS]}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    t0, clients = 1_000.0, ["c0", "c1", "c2"]
    cmds, audit, coord, metrics, sm = [b""], [], [], [], RoundStateMachine()
    sm.applied_index = 1  # the leader's no-op

    def add(**kw):
        cmds.append(pb.RoundCommand(**kw).SerializeToString())
        assert sm.apply(len(cmds), pb.RoundCommand(**kw))

    coord.append({"t": t0, "node": "r0", "term": 1, "event": "became_leader", "committed": 0})
    base = H
    for rid in range(2):
        ts = t0 + 10 * rid
        add(open=pb.OpenRound(round_id=rid, base_model_hash=base, cohort=clients,
                              deadline_unix_ms=int((ts + 5) * 1000), opened_unix_ms=int(ts * 1000)))
        for i, c in enumerate(clients):
            add(accept=pb.UpdateAccepted(round_id=rid, client_id=c, update_hash=H, n_samples=1, weight=1.0))
            t = ts + 1 + i + (10 if late and rid == 1 and c == "c2" else 0)
            audit.append({"t": t, "node": "r0", "term": 1, "fence_term": 1, "round_id": rid, "client_id": c,
                          "status": "ACCEPTED"})
        add(aggregated=pb.Aggregated(round_id=rid, result_hash=H,
                                     accepted_set_hash=sm.rounds[rid].accepted_set_digest()))
        new = f"{rid + 1}" * 64
        add(committed=pb.Committed(round_id=rid, model_hash=new, accepted_count=3))
        coord.append({"t": ts + 6, "node": "r0", "term": 1, "event": "round_committed", "round_id": rid})
        metrics.append({"round_id": rid, "outcome": "commit", "accepted": 3, "contributing": 3,
                        "test_acc": 0.8 + rid / 100, "leader": "r0", "round_time_s": 5.0})
        base = new
    coord.append({"t": t0 + 30, "node": "r0", "term": 1, "event": "finished", "committed": 2})
    for r in REPLICAS:
        st = FileStorage(state / r / "raft")
        n = len(cmds) if r != "r2" else len(cmds) - 1  # r2 lags one entry behind
        st.truncate_and_append(1, [Entry(1, c) for c in cmds[:n]])
        st.close()
    (state / "clients").mkdir(parents=True)
    for c in clients:
        (state / "clients" / f"{c}.jsonl").write_text(json.dumps({"t": t0, "client_id": c, "kind": "joined"}) + "\n")
    for name, rows in (("coordinator_events.jsonl", coord), ("submissions.jsonl", audit),
                       ("metrics.jsonl", metrics)):
        (run_dir / name).write_text("".join(json.dumps(x) + "\n" for x in rows))
    return run_dir


def test_replay_run_dir_matches_post(tmp_path):
    run_dir = _write_run(tmp_path)
    events, cfg = load_run(run_dir)
    assert cfg["round"]["min_participants"] == 3
    applied = [e for e in events if e["stream"] == "applied"]
    assert {e["node"] for e in applied} == set(REPLICAS) and all(e["synthetic"] for e in applied)
    assert [e["ts"] for e in events] == sorted(e["ts"] for e in events)

    async def go():
        col = Collector(LiveState(LiveChecks.from_config(cfg), clock="event"))
        await col.replay(run_dir)
        return col.state

    st = asyncio.run(go())
    res = st.check_results()
    for name in ("L-C1", "L-C2", "L-C4", "L-C5", "L-C6", "L-leaderless", "L-commit-gap"):
        assert res[name]["status"] == PASS, res[name]
    assert st.snapshot()["cluster"]["committed_rounds"] == 2 and len(st.accuracy) == 2
    cmp = compare_with_post(run_dir, res)
    assert all(v["agreement"] == "same" for v in cmp.values()), cmp


def test_replay_flags_late_accept_like_post(tmp_path):
    run_dir = _write_run(tmp_path, late=True)
    events, cfg = load_run(run_dir)
    ch = LiveChecks.from_config(cfg)
    for e in events:
        ch.observe(e)
    res = ch.results()
    assert res["L-C5"]["status"] == FAIL
    cmp = compare_with_post(run_dir, res)
    assert cmp["L-C5"]["post_status"] == FAIL and cmp["L-C5"]["agreement"] == "same"


def test_cli_replay_writes_summary(tmp_path, capsys):
    from dfl.obs.collector import main

    run_dir = _write_run(tmp_path)
    out = tmp_path / "live_checks.json"
    assert main(["--replay", str(run_dir), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "L-C4" in printed and "replayed" in printed
    assert json.loads(out.read_text())["checks"]["L-C2"]["status"] == PASS

"""Dashboard server: HTTP routes, the WebSocket (snapshot, then coalesced diffs), diff merging."""

import pytest

pytest.importorskip("fastapi", reason="pip install -e .[dash]")
pytest.importorskip("httpx", reason="TestClient needs httpx")

from fastapi.testclient import TestClient  # noqa: E402

from dfl.obs.collector import Collector, LiveState  # noqa: E402
from dfl.obs.dashboard.app import STATIC, create_app, merge_diffs  # noqa: E402
from dfl.obs.live_checks import LiveChecks  # noqa: E402

H = "a" * 64


def ev(stream, ts, node="r0", **kw):
    return {"stream": stream, "ts": float(ts), "node": node, **kw}


def round_events(rid=0, t0=100.0):
    out = [ev("raft", t0, role="leader", term=1, leader="r0")]
    for i, (kind, phase) in enumerate([("open", "collecting"), ("accept", "collecting"), ("accept", "collecting"),
                                       ("aggregated", "aggregated"), ("committed", "committed")]):
        out.append(ev("applied", t0 + 1 + i, "r0", index=1 + i, kind=kind, round=rid, ok=True, model_hash=H,
                      deadline=int((t0 + 30) * 1000), phase=phase))
    for c in ("c0", "c1"):
        out.append(ev("audit", t0 + 2, round_id=rid, client_id=c, status="ACCEPTED", t=t0 + 2, term=1, fence_term=1))
    out.append(ev("metrics", t0 + 7, round_id=rid, outcome="commit", contributing=2, accepted=2, test_acc=0.61,
                  test_loss=1.2, round_time_s=6.0))
    return out


def make(interval=0.02, events=()):
    col = Collector(LiveState(LiveChecks(k=2, replicas=1), clock="event"))
    for e in events:
        col.ingest(e)
    return col, create_app(col, interval=interval)


def test_static_page_exists():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "/ws" in html and "prefers-color-scheme" in html


def test_healthz_snapshot_metrics_and_index():
    col, app = make(events=round_events())
    with TestClient(app) as c:
        assert c.get("/healthz").json()["ok"] is True
        snap = c.get("/api/snapshot").json()
        assert snap["type"] == "snapshot" and snap["clock"] == "event"
        assert snap["rounds"]["0"]["outcome"] == "commit"
        assert snap["cluster"]["committed_rounds"] == 1 and snap["cluster"]["leader"] == "r0"
        assert snap["accuracy"][0]["test_acc"] == 0.61
        assert set(snap["checks"]) >= {"L-C1", "L-C2", "L-C4", "L-leaderless"}
        m = c.get("/metrics")
        assert m.status_code == 200 and m.headers["content-type"].startswith("text/plain")
        assert "dfl_round_committed_total 1.0" in m.text or "prometheus_client not installed" in m.text
        page = c.get("/")
        assert page.status_code == 200 and "DFL live dashboard" in page.text


def test_websocket_snapshot_then_diff():
    col, app = make(events=round_events(0))
    with TestClient(app) as c:
        with c.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "snapshot" and first["rounds"]["0"]["outcome"] == "commit"
            # ingest on the server's loop (the subscriber's queue is not thread-safe)
            for e in round_events(1, t0=200.0)[:3]:
                c.portal.call(col.ingest, e)
            d = ws.receive_json()
            assert d["type"] == "diff" and d["seq"] > first["seq"] and d["clock"] == "event"
            assert d["events"] and d["set"]["cluster"]["seq"] >= d["seq"] - 1
            assert any(n in d["set"]["nodes"] for n in ("r0",))


def test_diffs_are_coalesced_and_snapshot_diffs_deduped():
    col, app = make(interval=0.3)
    with TestClient(app) as c, c.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "snapshot"
        for e in round_events(0):
            c.portal.call(col.ingest, e)
        d = ws.receive_json()
        assert d["type"] == "diff"
        total = len(round_events(0))
        got = len(d["events"])
        while got < total:  # more may arrive after the first push; nothing may be lost or repeated
            got += len(ws.receive_json()["events"])
        assert got == total


def test_merge_diffs():
    a = {"seq": 1, "ts": 1.0, "event": {"n": 1}, "set": {"cluster": {"x": 1}, "rounds": {"0": {"p": 1}}},
         "append": {"accuracy": [1]}}
    b = {"seq": 2, "ts": 2.0, "event": {"n": 2}, "set": {"cluster": {"x": 2}, "rounds": {"0": {"p": 2}, "1": {"p": 3}}},
         "append": {"accuracy": [2]}}
    m = merge_diffs(merge_diffs(None, a), b)
    assert m["seq"] == 2 and [e["n"] for e in m["events"]] == [1, 2]
    assert m["set"]["cluster"] == {"x": 2} and m["set"]["rounds"] == {"0": {"p": 2}, "1": {"p": 3}}
    assert m["append"]["accuracy"] == [1, 2]


def test_malicious_clients_and_asr_series():
    """The attacker overlay: the malicious set from the run config, ASR from the metrics rows."""
    from dfl.config import load_config

    cfg = load_config(None, ["clients.n=6", 'attack={"name": "backdoor", "clients": [1, 4], "start_round": 2}'])
    state = LiveState(LiveChecks(k=2, replicas=1), clock="event", cfg=cfg)
    col = Collector(state)
    for e in round_events():
        col.ingest(e)
    col.ingest(ev("audit", 110, round_id=0, client_id="c004", status="ACCEPTED", t=110, term=1, fence_term=1))
    d = col.ingest(ev("metrics", 111, round_id=1, outcome="commit", test_acc=0.7, asr=0.42))
    snap = state.snapshot()
    assert snap["cluster"]["attack"] == {"name": "backdoor", "start_round": 2, "malicious": ["c001", "c004"]}
    assert snap["nodes"]["c004"].get("malicious") and not snap["nodes"]["c0"].get("malicious")
    assert d["append"]["accuracy"][0]["asr"] == 0.42 and snap["rounds"]["1"]["asr"] == 0.42
    assert snap["accuracy"][0]["asr"] is None  # round 0 logged no ASR
    assert LiveState().snapshot()["cluster"]["attack"] is None
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "malicious" in page and "asr" in page


def test_communication_and_loss_series():
    """Per-round traffic counters from the metrics rows reach the round records (communication panel),
    and test loss reaches the accuracy points (loss panel)."""
    col, _ = make(events=round_events())
    col.ingest(ev("metrics", 120, round_id=1, outcome="commit", test_acc=0.7, test_loss=0.9,
                  bytes_up=4_000_000, bytes_down=4_100_000, ctrl_bytes=60_000, cum_bytes=8_100_000))
    snap = col.state.snapshot()
    r1 = snap["rounds"]["1"]
    assert (r1["bytes_up"], r1["bytes_down"], r1["ctrl_bytes"], r1["cum_bytes"]) == (4_000_000, 4_100_000, 60_000,
                                                                                       8_100_000)
    assert snap["rounds"]["0"]["bytes_up"] is None  # round 0 logged no traffic
    assert [p["test_loss"] for p in snap["accuracy"]] == [1.2, 0.9]
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert all(k in page for k in ("comm_round", "comm_cum", "loss_round", "cum_bytes", "ctrl_bytes"))

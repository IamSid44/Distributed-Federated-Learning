"""collect push/merge on a synthetic three-node layout, then the checkers read the merged run."""

import json
from pathlib import Path

import yaml

from dfl.checkers.post import RunView
from dfl.deploy.collect import merge, merge_metrics, push


def _w(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _node(root: Path, host: str, events, audit, metrics, extra=None) -> Path:
    d = root / "procs" / host
    _w(d / "run" / "coordinator_events.jsonl", events)
    _w(d / "run" / "submissions.jsonl", audit)
    _w(d / "run" / "metrics.jsonl", metrics)
    (d / "run" / "config.yaml").write_text(yaml.safe_dump({"name": "x_deploy", "deploy": {"state_dir": "/gone"}}))
    for rel, text in (extra or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    return d


def test_merge_metrics_prefers_own_leader_rows():
    a = [{"round_id": 0, "outcome": "commit", "leader": "r0"}, {"round_id": 1, "backfilled_by": "r1"}]
    b = [{"round_id": 1, "outcome": "commit", "leader": "r0"}, {"round_id": 2, "backfilled_by": "r2"},
         {"round_id": 0, "backfilled_by": "r1"}]
    rows = merge_metrics([a, b])
    assert [r["round_id"] for r in rows] == [0, 1, 2]
    assert "backfilled_by" not in rows[0] and "backfilled_by" not in rows[1] and rows[2]["backfilled_by"] == "r2"


def test_merge_synthetic_layout(tmp_path):
    run = tmp_path / "runs" / "R"
    _node(run, "h0", [{"t": 1.0, "event": "became_leader", "node": "r0", "term": 1}],
          [{"t": 2.0, "status": "ACCEPTED", "client_id": "c0"}],
          [{"round_id": 0, "outcome": "commit"}],
          {"state/r0/raft/log.bin": "L0", "obs/coord_r0.jsonl": json.dumps({"ts": 1.0, "x": 1}) + "\n",
           "logs/coord_r0.log": "hello"})
    _node(run, "h1", [{"t": 0.5, "event": "became_leader", "node": "r1", "term": 2},
                      {"t": 3.0, "event": "finished", "node": "r1", "term": 2}],
          [{"t": 1.5, "status": "ACCEPTED", "client_id": "c1"}],
          [{"round_id": 0, "backfilled_by": "r1"}, {"round_id": 1, "outcome": "commit"}],
          {"state/r1/raft/log.bin": "L1", "run/meta.json": json.dumps({"finished": 9.0, "final_model_sha256": "h"})})
    _node(run, "h3", [], [], [], {"state/clients/c000.jsonl": "{}\n", "blobs/b1/ab/abc": "blob",
                                  "obs/coord_r0.jsonl": json.dumps({"ts": 0.5, "x": 0}) + "\n"})
    s = merge(run)
    assert s["finished"] and s["counts"] == {"coordinator_events.jsonl": 3, "submissions.jsonl": 2,
                                             "metrics.jsonl": 2}
    ev = [json.loads(x) for x in (run / "coordinator_events.jsonl").read_text().splitlines()]
    assert [e["t"] for e in ev] == [0.5, 1.0, 3.0]
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert rows == [{"round_id": 0, "outcome": "commit"}, {"round_id": 1, "outcome": "commit"}]
    assert (run / "metrics.parquet").exists()
    assert (run / "state" / "r0" / "raft" / "log.bin").read_text() == "L0"
    assert (run / "state" / "r1" / "raft" / "log.bin").read_text() == "L1"
    assert (run / "state" / "clients" / "c000.jsonl").exists() and (run / "blobs" / "b1" / "ab" / "abc").exists()
    obs = [json.loads(x)["x"] for x in (run / "obs" / "coord_r0.jsonl").read_text().splitlines()]
    assert obs == [0, 1]
    assert json.loads((run / "meta.json").read_text())["final_model_sha256"] == "h"
    again = merge(run)  # idempotent: state already moved, logs merged the same way
    assert again["counts"] == s["counts"] and (run / "state" / "r1" / "raft" / "log.bin").exists()


def test_runview_uses_merged_state_and_overrides(tmp_path):
    run = tmp_path / "R"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"deploy": {"state_dir": str(tmp_path / "gone")},
                                                     "round": {"min_participants": 1}}))
    _w(run / "coordinator_events.jsonl", [{"t": 2.0, "event": "b"}])
    _w(run / "coordinator_events.extra.jsonl", [{"t": 1.0, "event": "a"}])
    _w(run / "state" / "clients" / "c000.jsonl", [{"kind": "reveal"}])
    v = RunView(run)
    assert v.state_dir == run / "state" and [e["event"] for e in v.events] == ["a", "b"]
    assert len(v.client_events) == 1
    other = tmp_path / "elsewhere"
    (other / "clients").mkdir(parents=True)
    v2 = RunView(run, state_dir=other, skew_ms=50)
    assert v2.state_dir == other and v2.client_events == [] and v2.skew_ms == 50


def test_push_copies_node_dir(tmp_path):
    loc = tmp_path / "loc"
    (loc / "logs").mkdir(parents=True)
    (loc / "logs" / "a.log").write_text("x")
    plan = {"local_root": str(loc), "shared_root": str(tmp_path / "shared" / "R")}
    dst = push(plan, "h7")
    assert (dst / "logs" / "a.log").read_text() == "x" and dst == tmp_path / "shared" / "R" / "procs" / "h7"

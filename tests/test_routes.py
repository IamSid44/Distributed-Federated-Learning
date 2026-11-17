import copy
import json

import pytest

from dfl.deploy import plan_schema
from dfl.net import routes


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(routes.ENV, raising=False)
    routes.reload()
    yield
    routes.reload()


def test_identity_when_unset_or_missing(monkeypatch, tmp_path):
    assert routes.resolve("h1:7000") == "h1:7000"
    monkeypatch.setenv(routes.ENV, str(tmp_path / "nope.json"))
    assert routes.resolve("h1:7000") == "h1:7000"


def test_mapping_file(monkeypatch, tmp_path):
    f = tmp_path / "routes.json"
    f.write_text(json.dumps({"h1:7000": "127.0.0.1:31000"}))
    monkeypatch.setenv(routes.ENV, str(f))
    assert routes.resolve("h1:7000") == "127.0.0.1:31000"
    assert routes.resolve("h2:7100") == "h2:7100"  # unrouted: identity


def test_inline_json(monkeypatch):
    monkeypatch.setenv(routes.ENV, json.dumps({"h1:7000": "127.0.0.1:31000"}))
    assert routes.resolve("h1:7000") == "127.0.0.1:31000"
    assert routes.resolve("h2:7100") == "h2:7100"
    monkeypatch.setenv(routes.ENV, '{"h1:7000": "127.0.0.1:32000"}')  # env change is picked up
    assert routes.resolve("h1:7000") == "127.0.0.1:32000"


def test_bad_inline_json(monkeypatch):
    monkeypatch.setenv(routes.ENV, "{not json")
    with pytest.raises(ValueError):  # json.JSONDecodeError is a ValueError
        routes.resolve("h1:7000")


def test_common_routes_shim(monkeypatch):
    from dfl.common.routes import route

    monkeypatch.setenv(routes.ENV, json.dumps({"a:1": "b:2"}))
    assert route("a:1") == "b:2"
    assert route("c:3") == "c:3"


def test_cached_until_reload(monkeypatch, tmp_path):
    f = tmp_path / "routes.json"
    f.write_text(json.dumps({"h1:7000": "127.0.0.1:31000"}))
    monkeypatch.setenv(routes.ENV, str(f))
    assert routes.resolve("h1:7000") == "127.0.0.1:31000"
    f.write_text(json.dumps({"h1:7000": "127.0.0.1:32000"}))
    assert routes.resolve("h1:7000") == "127.0.0.1:31000"  # cached
    routes.reload()
    assert routes.resolve("h1:7000") == "127.0.0.1:32000"


def test_bad_routes_file(monkeypatch, tmp_path):
    f = tmp_path / "routes.json"
    f.write_text("[1, 2]")
    monkeypatch.setenv(routes.ENV, str(f))
    with pytest.raises(ValueError):
        routes.resolve("h1:7000")


PLAN = {
    "run_id": "r1", "local_root": "/tmp/u/dfl/1", "shared_root": "runs/r1",
    "obs_addr": "h0:20005", "engine_addr": "h0:20006",
    "nodes": [
        {"host": "h0", "agent_port": 20000,
         "procs": [{"name": "r0", "role": "coord", "argv": ["python", "-m", "dfl.coordinator.server"],
                    "restart": {"policy": "on_crash", "delay_s": 3.0}, "env": {"DFL_OBS_NODE": "r0"}}],
         "links": [{"listen_port": 31000, "upstream": "h1:20101", "dst_name": "b1"}]},
        {"host": "h1", "agent_port": 20000,
         "procs": [{"name": "b1", "role": "blob", "argv": ["python", "-m", "dfl.blobstore.service"],
                    "restart": {"policy": "always", "delay_s": 0}, "env": {}}],
         "links": []},
    ],
    "routes": {"h0": {"h1:20101": "127.0.0.1:31000"}},
}


def test_plan_schema_valid(tmp_path):
    plan_schema.dump(PLAN, tmp_path / "plan.json")
    assert plan_schema.load(tmp_path / "plan.json") == PLAN


@pytest.mark.parametrize("mutate, match", [
    (lambda p: p.pop("run_id"), "run_id"),
    (lambda p: p["nodes"][0]["procs"][0].update(role="boss"), "role"),
    (lambda p: p["nodes"][1]["procs"][0].update(name="r0"), "duplicate proc"),
    (lambda p: p["nodes"][0]["procs"][0]["restart"].update(policy="sometimes"), "policy"),
    (lambda p: p["nodes"][0]["links"][0].update(dst_name="zz"), "no proc named"),
    (lambda p: p["nodes"][0]["links"][0].update(upstream="h1"), "host:port"),
    (lambda p: p["routes"]["h0"].update({"h1:1": "127.0.0.1:39999"}), "not a link"),
    (lambda p: p["routes"].update(h9={}), "not a host"),
    (lambda p: p["nodes"][0].update(agent_port=True), "agent_port"),
])
def test_plan_schema_rejects(mutate, match):
    p = copy.deepcopy(PLAN)
    mutate(p)
    with pytest.raises(ValueError, match=match):
        plan_schema.validate(p)

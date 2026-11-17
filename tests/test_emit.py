import json
import socket
import threading
import time

import pytest

from dfl.obs import emit


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(emit.ENV_ADDR, raising=False)
    monkeypatch.delenv(emit.ENV_NODE, raising=False)
    emit.reset()
    yield
    emit.reset()


def test_local_jsonl(tmp_path):
    emit.configure(tmp_path / "obs", node="r0")
    emit.emit("round", round_id=3, phase="collecting", members={"b", "a"} - {"b"})
    emit.emit("chaos", action="kill", target="r1")
    lines = (tmp_path / "obs" / "r0.jsonl").read_text().splitlines()
    recs = [json.loads(x) for x in lines]
    assert [r["stream"] for r in recs] == ["round", "chaos"]
    assert all(r["node"] == "r0" and isinstance(r["ts"], float) for r in recs)
    assert recs[0]["round_id"] == 3 and recs[0]["members"] == ["a"]
    assert emit.stats() == {"sent": 0, "dropped": 0}  # no push address: nothing pushed


def test_no_config_is_a_noop():
    emit.emit("x", a=1)  # neither local dir nor push address
    assert emit.stats() == {"sent": 0, "dropped": 0}


def test_tcp_push(monkeypatch):
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    got: list[bytes] = []

    def serve():
        conn, _ = srv.accept()
        with conn:
            while chunk := conn.recv(65536):
                got.append(chunk)

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    monkeypatch.setenv(emit.ENV_ADDR, f"127.0.0.1:{port}")
    emit.configure(node="c7")
    for i in range(50):
        emit.emit("metric", i=i)
    assert emit.flush(5.0)
    emit.reset()  # closes the socket, so the server sees EOF
    t.join(5.0)
    srv.close()
    recs = [json.loads(x) for x in b"".join(got).decode().splitlines()]
    assert [r["i"] for r in recs] == list(range(50))
    assert {r["node"] for r in recs} == {"c7"} and {r["stream"] for r in recs} == {"metric"}


def test_dead_sink_never_blocks_and_counts_drops(monkeypatch, tmp_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here: every connect is refused (or times out)
    monkeypatch.setenv(emit.ENV_ADDR, f"127.0.0.1:{port}")
    emit.configure(tmp_path, node="n", queue_size=100)
    t0 = time.monotonic()
    for i in range(5000):
        emit.emit("spam", i=i)
    assert time.monotonic() - t0 < 2.0
    st = emit.stats()
    assert st["sent"] == 0 and st["dropped"] >= 5000 - 100
    assert len((tmp_path / "n.jsonl").read_text().splitlines()) == 5000  # local copy is complete


def test_config_push_used_when_env_unset():
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.settimeout(5.0)
    emit.configure(node="x", push=f"127.0.0.1:{port}")
    emit.emit("hello")
    conn, _ = srv.accept()
    conn.settimeout(5.0)
    data = conn.recv(65536)
    conn.close()
    srv.close()
    assert json.loads(data.decode().splitlines()[0])["stream"] == "hello"

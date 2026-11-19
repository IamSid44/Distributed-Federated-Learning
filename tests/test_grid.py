"""dfl.grid: opt-in run claims (several workers on one grid), stale claims, isolate, runner key."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from dfl import grid

ROOT = Path(__file__).resolve().parents[1]


def test_claim_is_exclusive_and_released(tmp_path):
    p = grid.try_claim("g_a", 0, root=tmp_path)
    assert p is not None and p.exists()
    c = json.loads(p.read_text())
    assert c["pid"] == os.getpid() and c["host"] == socket.gethostname()
    assert grid.try_claim("g_a", 0, root=tmp_path) is None  # held by a live process (this one)
    assert grid.try_claim("g_a", 1, root=tmp_path) is not None  # another seed is another run
    grid.release(p)
    assert not p.exists() and grid.try_claim("g_a", 0, root=tmp_path) is not None


def test_stale_claims_are_taken_over(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    path = grid.claim_path("g_b", 0, tmp_path)
    path.write_text(json.dumps({"host": socket.gethostname(), "pid": dead.pid, "t": time.time()}))
    assert grid.is_stale(grid.read_claim(path))
    assert grid.try_claim("g_b", 0, root=tmp_path) is not None  # dead pid on this host
    path.write_text(json.dumps({"host": "elsewhere", "pid": 1, "t": time.time()}))
    assert grid.try_claim("g_b", 0, root=tmp_path) is None  # other host, young: presumed alive
    assert grid.try_claim("g_b", 0, ttl=-1.0, root=tmp_path) is not None  # older than the ttl
    path.write_text("{torn")
    assert grid.try_claim("g_b", 0, root=tmp_path) is not None  # unreadable


def test_runner_key_resolution():
    assert grid.resolve_runner(None, {}) == "emulation"
    assert grid.resolve_runner(None, {"runner": "dfl.gossip.run"}) == "gossip"
    assert grid.resolve_runner("unlearning", {"runner": "gossip"}) == "unlearning"
    assert grid.resolve_runner(None, {"runner": "my.module"}) == "my.module"


def _toy_grid(tmp_path, **extra):
    """A grid whose runner is a tiny module that records its pid and argv (no training)."""
    mod = tmp_path / "toyrunner.py"
    mod.write_text("import json, os, sys\n"
                   "def main(argv):\n"
                   "    with open(os.environ['TOY_OUT'], 'a') as f:\n"
                   "        f.write(json.dumps({'pid': os.getpid(), 'argv': argv}) + '\\n')\n")
    g = {"base": str(ROOT / "experiments" / "spec_base.yaml"), "runner": "toyrunner", "name": "toy",
         "seeds": [0], "axes": {"x": {"a": {"rounds": 1}, "b": {"rounds": 2}}}, **extra}
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump(g))
    return path


def test_isolate_runs_each_entry_in_its_own_process(tmp_path, monkeypatch):
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("TOY_OUT", str(out))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), str(ROOT), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(grid, "finished", lambda name, seed: False)
    grid.main([str(_toy_grid(tmp_path))])
    inproc = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["pid"] for r in inproc] == [os.getpid()] * 2
    assert "name=toy_a" in inproc[0]["argv"] and "seed=0" in inproc[0]["argv"] and "--quiet" in inproc[0]["argv"]
    out.unlink()
    grid.main([str(_toy_grid(tmp_path, isolate=True))])
    iso = [json.loads(x) for x in out.read_text().splitlines()]
    pids = [r["pid"] for r in iso]
    assert len(pids) == 2 and os.getpid() not in pids and pids[0] != pids[1]
    assert [r["argv"] for r in iso] == [r["argv"] for r in inproc]


def test_claim_cli_skips_runs_held_elsewhere(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("TOY_OUT", str(out))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(grid, "finished", lambda name, seed: False)
    monkeypatch.setattr(grid, "CLAIMS", tmp_path / "_claims")
    held = grid.claim_path("toy_a", 0)
    held.parent.mkdir(parents=True)
    held.write_text(json.dumps({"host": "other-machine", "pid": 4242, "t": time.time()}))
    path = str(_toy_grid(tmp_path))
    grid.main([path, "--list", "--claim"])
    listing = capsys.readouterr().out
    assert "claimed by other-machine:4242" in listing and "toy_b\tseed=0\ttodo" in listing
    grid.main([path, "--claim", "--shard", "0/1"])
    ran = [json.loads(x)["argv"] for x in out.read_text().splitlines()]
    assert len(ran) == 1 and "name=toy_b" in ran[0]
    assert "claimed elsewhere" in capsys.readouterr().out
    assert held.exists() and not grid.claim_path("toy_b", 0).exists()  # ours released, theirs untouched


def test_gpu_memory_gate_and_cache_release_are_safe_without_a_gpu(monkeypatch):
    import torch

    from dfl import grid

    assert grid.wait_for_gpu_memory(0) == 0.0  # disabled
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert grid.wait_for_gpu_memory(50.0) == 0.0  # nothing to wait for on CPU
    grid.release_gpu_cache()  # must not raise


def test_gpu_memory_gate_waits_until_enough_is_free(monkeypatch):
    import torch

    from dfl import grid

    free = iter([2e9, 5e9, 20e9])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (next(free), 96e9))
    monkeypatch.setattr(grid.time, "sleep", lambda s: None)
    grid.wait_for_gpu_memory(16.0, poll_s=0.0)
    assert next(free, None) is None  # polled three times, stopped at 20 GB free


def test_gpu_gate_yields_to_a_fresh_reservation_file(monkeypatch, tmp_path):
    import os

    import torch

    from dfl import grid

    reserve = tmp_path / "reserve_gpu0"
    reserve.touch()
    polls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (90e9, 96e9))  # plenty free, but reserved

    def sleep(_):
        polls.append(1)
        if len(polls) == 3:
            reserve.unlink()  # the lane has loaded its model
    monkeypatch.setattr(grid.time, "sleep", sleep)
    grid.wait_for_gpu_memory(16.0, poll_s=0.0, yield_file=str(reserve))
    assert len(polls) == 3
    reserve.touch()
    old = reserve.stat().st_mtime - grid.RESERVE_TTL_S - 1
    os.utime(reserve, (old, old))  # a crashed lane's stale reservation does not block the grids
    assert not grid._reserved(str(reserve))

"""The W&B mirror is optional and must never change or break a run."""

import json

import pytest

from dfl.obs import wandb_sink
from dfl.runs import Run


def test_disabled_without_env(monkeypatch):
    monkeypatch.delenv("DFL_WANDB", raising=False)
    assert not wandb_sink.enabled()


def test_run_without_wandb_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("DFL_WANDB", raising=False)
    r = Run({"name": "t", "seed": 0}, root=tmp_path)
    assert r._wandb is None
    r.log({"round": 0, "acc": 0.5})
    r.finish()
    assert json.loads((r.dir / "metrics.jsonl").read_text().splitlines()[0])["acc"] == 0.5


def test_offline_mirror_and_sync(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("DFL_WANDB", "1")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    r = Run({"name": "e1_iid", "seed": 0}, root=tmp_path / "runs")
    assert r._wandb is not None
    for i in range(3):
        r.log({"round": i, "acc": 0.1 * i, "phase": "x", "nested": {"a": 1}})
    r.finish()
    assert wandb_sink.sync_run_dir(r.dir)
    assert wandb_sink._scalars({"a": True, "b": [1], "c": 1.5}) == {"a": 1, "c": 1.5}
    assert len(wandb_sink._wandb_id("x" * 200)) <= 64

"""End to end: a real multi-process deployment (3 Raft coordinator replicas, 2 blob nodes, 3 client
processes over gRPC on loopback) runs 2 rounds and passes every post-run checker.

The unit tests cover each piece; this is the one test that runs them together as separate processes.
It takes about a minute on a laptop CPU; set DFL_SKIP_DEPLOY_SMOKE=1 to skip it.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dfl.checkers.post import FAIL, RunView, check_run

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(bool(os.environ.get("DFL_SKIP_DEPLOY_SMOKE")), reason="DFL_SKIP_DEPLOY_SMOKE set")
def test_three_replica_deployment_commits_and_passes_checkers():
    name = "pytest_deploy_smoke"
    cmd = [sys.executable, "-m", "dfl.deploy.local", "--config", "experiments/demo/plain.yaml",
           "--replicas", "3", "--timeout", "240", "--grace", "5",
           f"name={name}", "rounds=2", "clients.n=3", "round.min_participants=2",
           "train.max_local_steps=10"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "DFL_WANDB": "0"}
    env.pop("DFL_OBS_ADDR", None)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=420, env=env)
    out = proc.stdout + proc.stderr
    run_line = [ln for ln in out.splitlines() if ln.startswith("run dir: ")]
    assert run_line, out[-3000:]
    run_dir = Path(run_line[-1][len("run dir: "):].strip())
    try:
        assert proc.returncode == 0, out[-3000:]
        rows = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x.strip()]
        committed = {r["round_id"] for r in rows if r.get("outcome") == "commit"}
        assert len(committed) >= 2, rows
        res = check_run(RunView(run_dir))
        failed = {k: v for k, v in res.items() if v[0] == FAIL}
        assert not failed, failed
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        for p in (ROOT / "runs" / "_procs").glob("*"):
            plan = p / "plan.json"
            if plan.exists() and run_dir.name in plan.read_text(encoding="utf-8", errors="ignore"):
                shutil.rmtree(p, ignore_errors=True)

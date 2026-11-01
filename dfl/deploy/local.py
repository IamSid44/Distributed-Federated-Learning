"""Run the full deployment on one machine: 2 blob nodes, the coordinator (or 3 Raft
replicas) and N clients, each its own OS process talking gRPC over localhost.

    python -m dfl.deploy.local --config CFG [--replicas 3] [--restart-after 3] [key=value ...]

Free ports are picked automatically and passed to every process as config
overrides, so all processes hash the same config. Process logs go to
runs/_procs/<stamp>/. The run name gets a `_deploy` suffix so analysis never
mixes deployed and emulated runs. A coordinator replica that dies (a failpoint
exits with code 137) is restarted from its on-disk state after
--restart-after seconds, as a crashed server would be.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

from dfl.config import config_hash, load_config
from dfl.data.shards import write_shards
from dfl.fedlora.data import load_domain
from dfl.runs import RUNS_ROOT
from dfl.workloads import is_fedlora


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--replicas", type=int, default=0, help="0: single coordinator; 3: Raft")
    ap.add_argument("--restart-after", type=float, default=3.0, help="restart a dead replica (s); <0: never")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    base = load_config(a.config, a.overrides)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    procdir = RUNS_ROOT / "_procs" / stamp
    procdir.mkdir(parents=True, exist_ok=True)
    b1, b2 = free_port(), free_port()
    overrides = [*a.overrides,
                 f"name={base['name']}_deploy",
                 f"deploy.blobs=[127.0.0.1:{b1}, 127.0.0.1:{b2}]",
                 f"deploy.state_dir={(procdir / 'state').as_posix()}"]
    if a.replicas:
        reps = [f"{{id: r{i}, client: '127.0.0.1:{free_port()}', raft: '127.0.0.1:{free_port()}'}}"
                for i in range(a.replicas)]
        overrides.append(f"deploy.replicas=[{', '.join(reps)}]")
    else:
        overrides.append(f"deploy.coordinator=127.0.0.1:{free_port()}")
    cfg = load_config(a.config, overrides)
    run_dir = RUNS_ROOT / f"{stamp}_{cfg['name']}_{config_hash(cfg)[:8]}"
    if is_fedlora(cfg):  # clients read their text domain from the cache dfl.fedlora.data builds
        fl = cfg["fedlora"]
        for d in fl["domains"][: int(cfg["clients"]["n"])]:
            load_domain(fl["model"], d, int(fl["seq_len"]), int(fl["n_train"]), int(fl["n_test"]))
    else:
        print(f"shards: {write_shards(cfg)}", flush=True)

    py = sys.executable
    procs: dict[str, subprocess.Popen] = {}
    commands: dict[str, list[str]] = {}

    def spawn(name: str, args: list[str]) -> subprocess.Popen:
        out = (procdir / f"{name}.log").open("a")
        p = subprocess.Popen([py, "-u", *args], stdout=out, stderr=subprocess.STDOUT, cwd=Path.cwd())
        procs[name], commands[name] = p, args
        return p

    blob_root = procdir / "blobs"
    spawn("blob1", ["-m", "dfl.blobstore.service", "--port", str(b1), "--root", str(blob_root / "b1"),
                    "--peers", f"127.0.0.1:{b2}"])
    spawn("blob2", ["-m", "dfl.blobstore.service", "--port", str(b2), "--root", str(blob_root / "b2"),
                    "--peers", f"127.0.0.1:{b1}"])
    cfg_args = ["--config", a.config, *overrides]
    coord_names = []
    if a.replicas:
        for r in cfg["deploy"]["replicas"]:
            name = f"coord_{r['id']}"
            spawn(name, ["-m", "dfl.coordinator.server", "--node-id", r["id"], "--run-dir", str(run_dir),
                         *cfg_args])
            coord_names.append(name)
    else:
        spawn("coordinator", ["-m", "dfl.coordinator.server", "--run-dir", str(run_dir), *cfg_args])
        coord_names.append("coordinator")
    for i in range(int(cfg["clients"]["n"])):
        spawn(f"client{i}", ["-m", "dfl.client.node", "--index", str(i), *cfg_args])
    print(f"started {len(procs)} processes, logs in {procdir}, run {run_dir.name}", flush=True)

    end = time.monotonic() + a.timeout
    restarts: dict[str, float] = {}
    code = 0
    try:
        while time.monotonic() < end:
            done = True
            for name in coord_names:
                p = procs[name]
                rc = p.poll()
                if rc is None:
                    done = False
                elif rc != 0 and a.restart_after >= 0:
                    done = False
                    due = restarts.setdefault(name, time.monotonic() + a.restart_after)
                    if time.monotonic() >= due:
                        print(f"{name} exited with {rc}; restarting from disk", flush=True)
                        restarts.pop(name)
                        spawn(name, commands[name])
                elif rc != 0:
                    code = rc
            if done:
                break
            time.sleep(0.2)
        else:
            print("timeout: coordinators still running", flush=True)
            code = 1
    finally:
        time.sleep(1.0)
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        for p in procs.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
    print(f"run dir: {run_dir}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

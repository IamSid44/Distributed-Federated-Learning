"""Run the full deployment on one machine: 2 blob nodes, the coordinator and N clients,
each its own OS process talking gRPC over localhost.

    python -m dfl.deploy.local --config experiments/e1/iid.yaml [key=value ...]

Free ports are picked automatically and passed to every process as config
overrides, so all processes hash the same config. Process logs go to
runs/_procs/<stamp>/. The run name gets a `_deploy` suffix so analysis never
mixes deployed and emulated runs.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

from dfl.config import load_config
from dfl.data.shards import write_shards
from dfl.runs import RUNS_ROOT


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    base = load_config(a.config, a.overrides)
    cport, b1, b2 = free_port(), free_port(), free_port()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    procdir = RUNS_ROOT / "_procs" / stamp
    procdir.mkdir(parents=True, exist_ok=True)
    overrides = [*a.overrides,
                 f"name={base['name']}_deploy",
                 f"deploy.coordinator=127.0.0.1:{cport}",
                 f"deploy.blobs=[127.0.0.1:{b1}, 127.0.0.1:{b2}]",
                 f"deploy.state_dir={(procdir / 'state').as_posix()}"]
    cfg = load_config(a.config, overrides)
    print(f"shards: {write_shards(cfg)}", flush=True)

    py = sys.executable
    procs: list[tuple[str, subprocess.Popen]] = []

    def spawn(name: str, args: list[str]) -> subprocess.Popen:
        out = (procdir / f"{name}.log").open("w")
        p = subprocess.Popen([py, "-u", *args], stdout=out, stderr=subprocess.STDOUT, cwd=Path.cwd())
        procs.append((name, p))
        return p

    blob_root = procdir / "blobs"
    spawn("blob1", ["-m", "dfl.blobstore.service", "--port", str(b1), "--root", str(blob_root / "b1"),
                    "--peers", f"127.0.0.1:{b2}"])
    spawn("blob2", ["-m", "dfl.blobstore.service", "--port", str(b2), "--root", str(blob_root / "b2"),
                    "--peers", f"127.0.0.1:{b1}"])
    cfg_args = ["--config", a.config, *overrides]
    coord = spawn("coordinator", ["-m", "dfl.coordinator.server", *cfg_args])
    for i in range(int(cfg["clients"]["n"])):
        spawn(f"client{i}", ["-m", "dfl.client.node", "--index", str(i), *cfg_args])
    print(f"started {len(procs)} processes, logs in {procdir}", flush=True)

    try:
        code = coord.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        print("timeout: coordinator still running", flush=True)
        code = 1
    finally:
        time.sleep(1.0)
        for _name, p in procs:
            if p.poll() is None:
                p.terminate()
        for _name, p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
    tail = (procdir / "coordinator.log").read_text().strip().splitlines()[-1:]
    print("\n".join(tail))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

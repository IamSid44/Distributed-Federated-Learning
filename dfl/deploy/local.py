"""Run the full deployment on one machine: 2 blob nodes, the coordinator (or 3 Raft
replicas) and N clients, each its own OS process talking gRPC over localhost.

    python -m dfl.deploy.local --config CFG [--replicas 3] [--restart-after 3] [key=value ...]

Free ports are picked automatically and passed to every process as config
overrides, so all processes hash the same config. Process logs go to
runs/_procs/<stamp>/. The run name gets a `_deploy` suffix so analysis never
mixes deployed and emulated runs. A coordinator replica that dies (a failpoint
exits with code 137) is restarted from its on-disk state after
--restart-after seconds, as a crashed server would be.

LocalDeployment is also what the chaos engine (dfl.chaos.engine) drives: it can give each
process its own environment (fault-proxy routes) and kill or restart processes by name.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from dfl.config import config_hash, load_config
from dfl.data.shards import write_shards
from dfl.runs import RUNS_ROOT
from dfl.workloads import is_fedlora


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalDeployment:
    def __init__(self, config: str, overrides: list[str], replicas: int = 0, restart_after: float = 3.0):
        base = load_config(config, overrides)
        self.stamp = time.strftime("%Y%m%d-%H%M%S")
        self.procdir = RUNS_ROOT / "_procs" / self.stamp
        self.procdir.mkdir(parents=True, exist_ok=True)
        self.blob_ports = [free_port(), free_port()]
        self.overrides = [*overrides,
                          f"name={base['name']}_deploy",
                          f"deploy.blobs=[127.0.0.1:{self.blob_ports[0]}, 127.0.0.1:{self.blob_ports[1]}]",
                          f"deploy.state_dir={(self.procdir / 'state').as_posix()}"]
        if replicas:
            reps = [f"{{id: r{i}, client: '127.0.0.1:{free_port()}', raft: '127.0.0.1:{free_port()}'}}"
                    for i in range(replicas)]
            self.overrides.append(f"deploy.replicas=[{', '.join(reps)}]")
        else:
            self.overrides.append(f"deploy.coordinator=127.0.0.1:{free_port()}")
        self.config = config
        self.cfg = load_config(config, self.overrides)
        self.run_dir = RUNS_ROOT / f"{self.stamp}_{self.cfg['name']}_{config_hash(self.cfg)[:8]}"
        self.restart_after = restart_after
        self.procs: dict[str, subprocess.Popen] = {}
        self.commands: dict[str, list[str]] = {}
        self.envs: dict[str, dict | None] = {}
        self.coord_names: list[str] = []
        self.client_names: list[str] = []
        self.killed: set[str] = set()  # killed on purpose by the chaos engine: never restarted
        self._restarts: dict[str, float] = {}

    # ---------------------------------------------------------------- addresses
    def blob_addrs(self) -> dict[str, str]:
        return {f"blob{i + 1}": f"127.0.0.1:{p}" for i, p in enumerate(self.blob_ports)}

    def replicas(self) -> list[dict]:
        return list(self.cfg["deploy"].get("replicas") or [])

    def coord_addrs(self) -> dict[str, str]:
        """Process name -> client-facing address."""
        reps = self.replicas()
        if reps:
            return {f"coord_{r['id']}": r["client"] for r in reps}
        return {"coordinator": self.cfg["deploy"]["coordinator"]}

    def raft_addrs(self) -> dict[str, str]:
        return {f"coord_{r['id']}": r["raft"] for r in self.replicas()}

    def n_clients(self) -> int:
        return int(self.cfg["clients"]["n"])

    # ---------------------------------------------------------------- processes
    def prepare_data(self) -> None:
        if is_fedlora(self.cfg):  # clients read their text domain from the cache dfl.fedlora.data builds
            from dfl.fedlora.data import load_domain

            fl = self.cfg["fedlora"]
            for d in fl["domains"][: self.n_clients()]:
                load_domain(fl["model"], d, int(fl["seq_len"]), int(fl["n_train"]), int(fl["n_test"]))
        else:
            print(f"shards: {write_shards(self.cfg)}", flush=True)

    def spawn(self, name: str, args: list[str], env: dict | None = None) -> subprocess.Popen:
        out = (self.procdir / f"{name}.log").open("a")
        full_env = None if env is None else {**os.environ, **env}
        p = subprocess.Popen([sys.executable, "-u", *args], stdout=out, stderr=subprocess.STDOUT, cwd=Path.cwd(),
                             env=full_env)
        self.procs[name], self.commands[name], self.envs[name] = p, args, env
        return p

    def start(self, env_for: Callable[[str], dict | None] = lambda name: None) -> None:
        self.prepare_data()
        blob_root = self.procdir / "blobs"
        b1, b2 = self.blob_ports
        self.spawn("blob1", ["-m", "dfl.blobstore.service", "--port", str(b1), "--root", str(blob_root / "b1"),
                             "--peers", f"127.0.0.1:{b2}"], env_for("blob1"))
        self.spawn("blob2", ["-m", "dfl.blobstore.service", "--port", str(b2), "--root", str(blob_root / "b2"),
                             "--peers", f"127.0.0.1:{b1}"], env_for("blob2"))
        cfg_args = ["--config", self.config, *self.overrides]
        if self.replicas():
            for r in self.replicas():
                name = f"coord_{r['id']}"
                self.spawn(name, ["-m", "dfl.coordinator.server", "--node-id", r["id"], "--run-dir",
                                  str(self.run_dir), *cfg_args], env_for(name))
                self.coord_names.append(name)
        else:
            self.spawn("coordinator", ["-m", "dfl.coordinator.server", "--run-dir", str(self.run_dir), *cfg_args],
                       env_for("coordinator"))
            self.coord_names.append("coordinator")
        for i in range(self.n_clients()):
            name = f"client{i}"
            self.spawn(name, ["-m", "dfl.client.node", "--index", str(i), *cfg_args], env_for(name))
            self.client_names.append(name)
        print(f"started {len(self.procs)} processes, logs in {self.procdir}, run {self.run_dir.name}", flush=True)

    def kill(self, name: str, restart: bool = False) -> None:
        """Hard-kill one process (like SIGKILL). Coordinators restart from disk only if asked."""
        p = self.procs.get(name)
        if p is not None and p.poll() is None:
            p.kill()
        if not restart:
            self.killed.add(name)

    def tick(self) -> tuple[bool, int]:
        """One supervision step. Returns (finished, exit code)."""
        done, code = True, 0
        for name in self.coord_names:
            p = self.procs[name]
            rc = p.poll()
            if rc is None:
                done = False
            elif name in self.killed:
                continue
            elif rc != 0 and self.restart_after >= 0:
                done = False
                due = self._restarts.setdefault(name, time.monotonic() + self.restart_after)
                if time.monotonic() >= due:
                    print(f"{name} exited with {rc}; restarting from disk", flush=True)
                    self._restarts.pop(name)
                    self.spawn(name, self.commands[name], self.envs[name])
            elif rc != 0:
                code = rc
        return done, code

    def stop(self) -> None:
        time.sleep(1.0)
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--replicas", type=int, default=0, help="0: single coordinator; 3: Raft")
    ap.add_argument("--restart-after", type=float, default=3.0, help="restart a dead replica (s); <0: never")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    dep = LocalDeployment(a.config, a.overrides, a.replicas, a.restart_after)
    dep.start()
    end = time.monotonic() + a.timeout
    code = 0
    try:
        while time.monotonic() < end:
            done, code = dep.tick()
            if done:
                break
            time.sleep(0.2)
        else:
            print("timeout: coordinators still running", flush=True)
            code = 1
    finally:
        dep.stop()
    print(f"run dir: {dep.run_dir}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

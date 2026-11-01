"""Machine-level network faults for the Docker deployment (Linux hosts): `tc netem` on the host
interface, from inside any container of that machine (host network + NET_ADMIN), plus process
kills via `docker kill`. On one Windows/macOS laptop use the proxy-based chaos engine instead.

    python -m dfl.chaos.netem set   --service coord-r1 --delay 300 --loss 5 [--rate 10mbit] [--iface eth0]
    python -m dfl.chaos.netem clear --service coord-r1
    python -m dfl.chaos.netem kill  --service coord-r1   # docker kill; restart: on-failure revives it
"""

from __future__ import annotations

import argparse
import subprocess

COMPOSE = ["docker", "compose", "-f", "deploy/docker/compose.yaml", "--env-file", "deploy/docker/.env"]


def run(args: list[str]) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["set", "clear", "kill"])
    ap.add_argument("--service", required=True, help="any compose service running on the target machine")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--delay", type=float, default=0.0, help="ms")
    ap.add_argument("--jitter", type=float, default=0.0, help="ms")
    ap.add_argument("--loss", type=float, default=0.0, help="percent")
    ap.add_argument("--rate", default="", help="e.g. 10mbit")
    a = ap.parse_args(argv)
    exec_ = [*COMPOSE, "exec", a.service]
    if a.action == "kill":
        run([*COMPOSE, "kill", a.service])
    elif a.action == "clear":
        run([*exec_, "tc", "qdisc", "del", "dev", a.iface, "root"])
    else:
        spec = ["netem", "delay", f"{a.delay}ms"]
        if a.jitter:
            spec.append(f"{a.jitter}ms")
        if a.loss:
            spec += ["loss", f"{a.loss}%"]
        if a.rate:
            spec += ["rate", a.rate]
        run([*exec_, "tc", "qdisc", "replace", "dev", a.iface, "root", *spec])


if __name__ == "__main__":
    main()

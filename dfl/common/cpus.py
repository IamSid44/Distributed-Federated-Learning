"""How many CPUs this process may really use, and how many torch threads a client should take.

os.cpu_count() reports every core of the machine, even inside a SLURM allocation or a cpuset
that grants only a few of them. Sizing thread pools from it oversubscribes the allocation: on an
8-CPU job on a 96-core node, 4 clients took ~19 threads each and local training ran ~10x slower
than the deadline allowed.
"""

from __future__ import annotations

import os


def usable_cpus() -> int:
    """CPUs this process may run on (its affinity mask where the OS has one, else the core count)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):  # Windows and macOS have no sched_getaffinity
        return max(1, os.cpu_count() or 1)


def client_threads(n_clients: int) -> int:
    """Torch threads for one of `n_clients` processes sharing this machine with a coordinator.
    An explicit OMP_NUM_THREADS (set by the launchers) wins."""
    env = os.environ.get("OMP_NUM_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, usable_cpus() // (n_clients + 1))

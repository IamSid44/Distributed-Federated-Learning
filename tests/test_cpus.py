import os

import pytest

from dfl.common import cpus


def test_explicit_omp_num_threads_wins(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert cpus.client_threads(4) == 3


def test_threads_come_from_the_allocation_not_the_machine(monkeypatch):
    # a SLURM job granted 8 CPUs on a 96-core node: 4 clients + 1 coordinator share the 8, not the 96
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    assert cpus.usable_cpus() == 8
    assert cpus.client_threads(4) == 1
    assert cpus.client_threads(1) == 4


@pytest.mark.parametrize("bad", ["", "0", "x"])
def test_ignores_unusable_omp_values(monkeypatch, bad):
    monkeypatch.setenv("OMP_NUM_THREADS", bad)
    monkeypatch.setattr(cpus, "usable_cpus", lambda: 10)
    assert cpus.client_threads(4) == 2


def test_falls_back_to_cpu_count_without_affinity(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert cpus.usable_cpus() == 6

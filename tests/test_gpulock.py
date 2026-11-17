import threading
import time

from dfl.common.gpulock import gpu_lock


def test_lock_is_exclusive_across_handles(tmp_path):
    """Two holders of the same lock file never overlap (each opens its own handle, as two
    processes would)."""
    path = tmp_path / "sub" / "gpu.lock"
    inside, overlaps, order = [0], [], []

    def worker(name):
        with gpu_lock(path):
            inside[0] += 1
            if inside[0] > 1:
                overlaps.append(name)
            order.append(name)
            time.sleep(0.15)
            inside[0] -= 1

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=20)
    assert sorted(order) == [0, 1, 2]
    assert not overlaps


def test_lock_released_after_block_and_on_error(tmp_path):
    path = tmp_path / "gpu.lock"
    try:
        with gpu_lock(path):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    with gpu_lock(path):  # would hang if the lock leaked
        pass

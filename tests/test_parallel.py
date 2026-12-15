import threading
import time

import pytest

from onecat.parallel import THREAD_PIXELS, n_band_threads, n_threads, thread_map, threads_for


def test_thread_map_keeps_order_and_bounds_items_in_flight() -> None:
    lock, running, peak = threading.Lock(), [0], [0]

    def work(i: int) -> int:
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.01 * (5 - i % 5))            # later items finish first
        with lock:
            running[0] -= 1
        return i * i

    assert list(thread_map(work, range(20), threads=3)) == [i * i for i in range(20)]
    assert 1 < peak[0] <= 3


def test_thread_map_serial_and_errors() -> None:
    assert list(thread_map(lambda x: x + 1, [1, 2, 3], threads=1)) == [2, 3, 4]
    assert list(thread_map(lambda x: x, [])) == []

    def fail(i: int) -> int:
        if i == 2:
            raise ValueError("band 2")
        return i

    with pytest.raises(ValueError, match="band 2"):
        list(thread_map(fail, range(5), threads=2))


def test_thread_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONECAT_THREADS", "3")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "32")
    assert n_threads() == 3
    monkeypatch.delenv("ONECAT_THREADS")
    assert n_threads() == 32
    assert n_band_threads() == 32                                  # default: as many as the threads
    monkeypatch.setenv("ONECAT_BAND_THREADS", "4")
    assert n_band_threads() == 4 and n_threads() == 32
    assert threads_for((100, 100)) == 1
    assert threads_for(THREAD_PIXELS) is None

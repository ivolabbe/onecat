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


def test_band_threads_follow_the_memory_limit_and_a_set_value_wins(monkeypatch):
    """Without ONECAT_BAND_THREADS: as many bands as fit MEMORY_FRACTION of the memory limit (ONECAT_MEMORY_GB, else
    the SLURM job's), at most the threads; ONECAT_BAND_THREADS, when set, wins."""
    from onecat import parallel as par

    for key in ("ONECAT_BAND_THREADS", "ONECAT_MEMORY_GB", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ONECAT_THREADS", "64")
    npix = 25344 * 34560                                                   # the UDS mosaic
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(514 * 1000))              # MB: a 514 GB node
    fit = int((0.8 * 514e3 * 2**20 - par.BASE_BYTES * npix) // (par.BAND_BYTES * npix))
    assert par.memory_limit() == (514e3 * 2**20, "SLURM_MEM_PER_NODE")
    assert par.n_band_threads(npix) == fit == 10
    monkeypatch.setenv("ONECAT_MEMORY_GB", "256")                          # the user's limit beats the job's
    assert par.n_band_threads(npix) == 4
    monkeypatch.setenv("ONECAT_MEMORY_GB", "10")                           # not even one band: still 1, with a warning
    assert par.n_band_threads(npix) == 1
    assert "expected peak" in par.describe(npix, 29)
    monkeypatch.setenv("ONECAT_MEMORY_GB", "4000")                         # memory to spare: the threads cap it
    assert par.n_band_threads(npix) == 64
    assert par.n_band_threads(4096 * 4096) == 64 and par.n_band_threads() == 64
    monkeypatch.setenv("ONECAT_BAND_THREADS", "3")
    assert par.n_band_threads(npix) == 3


def test_threads_default_to_the_machine(monkeypatch):
    from onecat import parallel as par

    monkeypatch.delenv("ONECAT_THREADS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert par.n_threads() == par.machine_cpus() >= 1
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    assert par.n_threads() == 16
    monkeypatch.setenv("ONECAT_THREADS", "2")
    assert par.n_threads() == 2

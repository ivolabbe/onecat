"""Threads for work that is independent per band (or per template).

numpy and scipy release the GIL in their image loops, so bands run in parallel in threads, without copies of the
images (4 threads on 3000^2 float32: 3.3-3.8 times faster for correlate1d, binary_erosion, distance_transform_edt,
argsort and percentile). Results come back in the order of the items, so a reduction over them gives the same
numbers as a plain loop.

Defaults follow the machine, and a limit that is set wins:

    threads (n_threads)            ONECAT_THREADS, else SLURM_CPUS_PER_TASK, else the CPUs this process may use (on
                                   Apple silicon its performance cores)
    memory (memory_limit)          ONECAT_MEMORY_GB, else the SLURM job's memory, else the cgroup limit, else the RAM
    bands at once (n_band_threads) ONECAT_BAND_THREADS, else as many as fit MEMORY_FRACTION of the memory for the
                                   image (BAND_BYTES per pixel each, on top of BASE_BYTES), at most the threads
"""
from __future__ import annotations

import logging
import os
import platform
import subprocess
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

import numpy as np

T = TypeVar("T")
R = TypeVar("R")

log = logging.getLogger(__name__)

THREAD_PIXELS = 2**20    # images below this size (stamps, injection windows) run in a plain loop: no pool overhead
# make_catalog's memory in bytes per image pixel (tracemalloc on a 4096^2 window of UDS, 4 bands, e56a59f, 2026-12-16;
# onecat bench measures them on the data): one band in flight (its float32 science and weight, matched-filter S/N,
# masks, blank values), the arrays of the whole image at the band steps, and the peak of the steps on G (any threads)
BAND_BYTES = 44.0
BASE_BYTES = 21.0
G_BYTES = 70.0
MEMORY_FRACTION = 0.8    # of the memory limit, for the arrays above (the rest: Python, libraries, page cache)


def threads_for(shape: tuple[int, ...] | int) -> int | None:
    """Threads for work on images of this shape (or size): 1 below THREAD_PIXELS, else None (n_threads())."""
    return 1 if int(np.prod(shape)) < THREAD_PIXELS else None


def machine_cpus() -> int:
    """CPUs this process may use: its CPU affinity (Linux), on Apple silicon the performance cores (the efficiency
    cores keep the system responsive), else os.cpu_count()."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.perflevel0.logicalcpu"], capture_output=True, text=True,
                                 check=True, timeout=5).stdout
            return max(1, int(out))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return max(1, os.cpu_count() or 1)


def n_threads() -> int:
    """Threads for work on parts of an image (strips, regions, templates; little memory each): ONECAT_THREADS, else
    SLURM_CPUS_PER_TASK, else machine_cpus()."""
    for key in ("ONECAT_THREADS", "SLURM_CPUS_PER_TASK"):
        if os.environ.get(key):
            return max(1, int(os.environ[key]))
    return machine_cpus()


def memory_limit() -> tuple[float, str]:
    """(bytes, where from) of the memory this process may use: ONECAT_MEMORY_GB, else the SLURM job's
    (SLURM_MEM_PER_NODE, or SLURM_MEM_PER_CPU x SLURM_CPUS_PER_TASK; MB), else the cgroup limit, else the RAM."""
    if os.environ.get("ONECAT_MEMORY_GB"):
        return float(os.environ["ONECAT_MEMORY_GB"]) * 1e9, "ONECAT_MEMORY_GB"
    if os.environ.get("SLURM_MEM_PER_NODE"):
        return float(os.environ["SLURM_MEM_PER_NODE"]) * 2**20, "SLURM_MEM_PER_NODE"
    if os.environ.get("SLURM_MEM_PER_CPU"):
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 1)
        return float(os.environ["SLURM_MEM_PER_CPU"]) * 2**20 * cpus, "SLURM_MEM_PER_CPU x SLURM_CPUS_PER_TASK"
    try:
        value = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if value != "max":
            return float(value), "cgroup memory.max"
    except OSError:
        pass
    if platform.system() == "Darwin":
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True, timeout=5)
        return float(out.stdout), "RAM"
    return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")), "RAM"


def bands_that_fit(npix: float, memory: float) -> int:
    """Bands in flight whose arrays fit MEMORY_FRACTION of `memory` (bytes) on an image of npix pixels (0: none)."""
    return int((MEMORY_FRACTION * memory - BASE_BYTES * npix) // max(BAND_BYTES * npix, 1.0))


def n_band_threads(npix: float | None = None) -> int:
    """Whole bands worked on at once (each holds its band-sized arrays): ONECAT_BAND_THREADS, else, for an image of
    npix pixels, as many as fit the memory (bands_that_fit, memory_limit), at least 1 and at most n_threads(). Each
    band's own strips and regions run in n_threads() threads. npix None: n_threads()."""
    value = os.environ.get("ONECAT_BAND_THREADS")
    if value:
        return max(1, int(value))
    if npix is None:
        return n_threads()
    return max(1, min(n_threads(), bands_that_fit(npix, memory_limit()[0])))


def describe(npix: float, n_bands: int) -> str:
    """One line on the compute settings for an image of npix pixels and n_bands bands, with the expected peak; a
    warning if it exceeds the memory limit."""
    memory, source = memory_limit()
    threads, at_once = n_threads(), min(n_band_threads(npix), n_bands)
    peak = max(BASE_BYTES + at_once * BAND_BYTES, G_BYTES) * npix
    if peak > memory:
        log.warning("expected peak %.0f GB is above the memory limit %.0f GB (%s): set ONECAT_MEMORY_GB or "
                    "ONECAT_BAND_THREADS lower, or use a larger node", peak / 1e9, memory / 1e9, source)
    how = "ONECAT_BAND_THREADS" if os.environ.get("ONECAT_BAND_THREADS") else "fit in memory"
    return (f"{threads} threads, {at_once} of {n_bands} bands at once ({how}); memory limit {memory / 1e9:.0f} GB "
            f"({source}), expected peak {peak / 1e9:.1f} GB on {npix / 1e6:.0f} Mpx")


def thread_map(fn: Callable[[T], R], items: Iterable[T], threads: int | None = None) -> Iterator[R]:
    """fn(item) for every item in threads, yielded in the order of the items, with at most `threads` items running or
    waiting to be taken (so memory holds about one band per thread). threads: default n_threads(); 1: a plain loop.
    An exception in fn is raised when its result is taken."""
    n = n_threads() if threads is None else max(1, threads)
    items = list(items)
    if n == 1 or len(items) <= 1:
        yield from map(fn, items)
        return
    with ThreadPoolExecutor(n) as pool:
        todo = iter(items)
        running = deque(pool.submit(fn, x) for _, x in zip(range(n), todo))
        while running:
            result = running.popleft().result()
            nxt = next(todo, _END)
            if nxt is not _END:
                running.append(pool.submit(fn, nxt))
            yield result


_END = object()

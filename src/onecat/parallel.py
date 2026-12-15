"""Threads for work that is independent per band (or per template).

numpy and scipy release the GIL in their image loops, so bands run in parallel in threads, without copies of the
images (4 threads on 3000^2 float32: 3.3-3.8 times faster for correlate1d, binary_erosion, distance_transform_edt,
argsort and percentile). Results come back in the order of the items, so a reduction over them gives the same
numbers as a plain loop.
"""
from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import numpy as np

T = TypeVar("T")
R = TypeVar("R")

THREAD_PIXELS = 2**20    # images below this size (stamps, injection windows) run in a plain loop: no pool overhead


def threads_for(shape: tuple[int, ...] | int) -> int | None:
    """Threads for work on images of this shape (or size): 1 below THREAD_PIXELS, else None (n_threads())."""
    return 1 if int(np.prod(shape)) < THREAD_PIXELS else None


def n_threads() -> int:
    """Threads for work on parts of an image (strips, regions, templates; little memory each): ONECAT_THREADS, else
    SLURM_CPUS_PER_TASK, else at most 8 (the CPUs)."""
    for key in ("ONECAT_THREADS", "SLURM_CPUS_PER_TASK"):
        if os.environ.get(key):
            return max(1, int(os.environ[key]))
    return max(1, min(8, os.cpu_count() or 1))


def n_band_threads() -> int:
    """Whole bands worked on at once (each holds its band-sized arrays: the memory, see onecat bench):
    ONECAT_BAND_THREADS, else n_threads(). Each band's own strips and regions run in n_threads() threads."""
    value = os.environ.get("ONECAT_BAND_THREADS")
    return max(1, int(value)) if value else n_threads()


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

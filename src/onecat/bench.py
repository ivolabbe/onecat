"""Benchmark of a detection run on one window of the data, and the settings it recommends for the whole image on
each kind of node.

Two settings (onecat.parallel): ONECAT_BAND_THREADS, the whole bands worked on at once, each holding its band-sized
arrays (the memory); ONECAT_THREADS, the threads on parts of an image (strips, regions, templates; the cores). On one
window (noiseqa.qa_windows: data in every band, the most overlap regions) the benchmark

    1. measures the peak memory of make_catalog (no noise QA, nothing written) with 1 and 2 bands at once and one
       thread (tracemalloc; numpy reports its arrays to it): the difference is the memory of one band in flight, the
       rest the image-sized arrays, both in bytes per pixel (they do not depend on the machine);
    2. times make_catalog at 1, 2, 4, ... threads up to the CPUs, with as many bands at once as fit this machine's
       memory for the whole image;
    3. times the strip pass of the build (DetectionImage.build with like=, the only pass that strip_rows changes) for
       every strip size, in pixels per strip, so that the result carries over to the width of the whole image;
    4. per node (cores, memory): bands at once, the most (at most the cores) whose arrays fit in `mem_fraction` of
       the memory; threads, the cores; the expected peak; the expected hours, the window's time at the largest
       measured threads up to the cores times the ratio of the pixels. strip_rows for the whole image's width.

The times depend on the machine: run the benchmark on the kind of node it advises for. The window's in-memory bands
are not counted (the whole image is memory-mapped).
"""
from __future__ import annotations

import json
import logging
import os
import time
import tracemalloc
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from astropy.table import Table

from onecat.bands import Bands
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage
from onecat.templates import Template

log = logging.getLogger(__name__)

STRIP_PIXELS = (2**20, 2**22, 2**24, 2**26)   # pixels per strip: 1M to 67M (1024 rows of a 34560 px mosaic: 35M)


@dataclass
class Bench:
    """A benchmark (run_bench) and its recommendations for an image of `shape`.

    Attributes:
        catalog: threads, band_threads, seconds of make_catalog on the window.
        strips: strip_pixels, strip_rows (of the window), threads, seconds of the strip pass.
        nodes: per node: node, cores, memory_gb, band_threads, threads, peak_gb, hours, timed_threads.
        window: (row, column, rows, columns) of the window.
        bytes_band: bytes per pixel of one band in flight.
        bytes_base: bytes per pixel of the rest of make_catalog.
        shape: the whole image.
        strip_rows: recommended DetectConfig.strip_rows for the width of `shape`.
    """

    catalog: Table
    strips: Table
    nodes: Table
    window: tuple[int, int, int, int]
    bytes_band: float
    bytes_base: float
    shape: tuple[int, int]
    strip_rows: int

    def to_json(self) -> dict:
        rows = lambda t: [{c: (v.item() if hasattr(v, "item") else v) for c, v in zip(t.colnames, r, strict=True)}
                          for r in t]
        return {"window": list(self.window), "shape": list(self.shape), "bytes_band": self.bytes_band,
                "bytes_base": self.bytes_base, "strip_rows": self.strip_rows, "nodes": rows(self.nodes),
                "catalog": rows(self.catalog), "strips": rows(self.strips)}


def doubling(cpus: int) -> list[int]:
    """1, 2, 4, ... up to cpus, and cpus itself."""
    out = [1]
    while out[-1] * 2 < cpus:
        out.append(out[-1] * 2)
    return sorted({*out, max(1, cpus)})


@contextmanager
def threads_env(threads: int, band_threads: int | None = None) -> Iterator[None]:
    """ONECAT_THREADS and ONECAT_BAND_THREADS (default: threads) set inside the block."""
    keys = ("ONECAT_THREADS", "ONECAT_BAND_THREADS")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(ONECAT_THREADS=str(threads), ONECAT_BAND_THREADS=str(band_threads or threads))
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def time_catalog(bands: Bands, bank: Sequence[Template], cfg: DetectConfig, seg_cfg: SegmentConfig, threads: int,
                 band_threads: int | None = None, trace: bool = False) -> tuple[float, float]:
    """(seconds, peak bytes traced or NaN) of make_catalog (no noise QA, nothing written)."""
    from onecat.pipeline import CatalogConfig, make_catalog

    with threads_env(threads, band_threads):
        if trace:
            tracemalloc.start()
        try:
            t = time.perf_counter()
            make_catalog(bands, list(bank), cfg, seg_cfg, CatalogConfig(noise_qa="off"))
            return time.perf_counter() - t, (tracemalloc.get_traced_memory()[1] if trace else float("nan"))
        finally:
            if trace:
                tracemalloc.stop()


def time_strips(bands: Bands, bank: Sequence[Template], scan: DetectionImage, cfg: DetectConfig, threads: int,
                strip_pixels: Sequence[int] = STRIP_PIXELS) -> Table:
    """Seconds of the strip pass for every strip size, at `threads`."""
    width = bands.shape[1]
    rows = []
    for sp in strip_pixels:
        sr = int(min(bands.shape[0], max(16, sp // width)))
        with threads_env(threads):
            t = time.perf_counter()
            DetectionImage.build(bands, bank, replace(cfg, strip_rows=sr), like=scan)
            sec = time.perf_counter() - t
        rows.append((sr * width, sr, threads, sec))
        log.info("strip pass: %d px per strip (%d rows), %d threads: %.2f s", sr * width, sr, threads, sec)
    return Table(rows=rows, names=("strip_pixels", "strip_rows", "threads", "seconds"))


def bands_that_fit(bytes_band: float, bytes_base: float, shape: tuple[int, int], memory_gb: float,
                   mem_fraction: float = 0.8) -> int:
    """Bands at once whose arrays fit in mem_fraction of memory_gb on an image of `shape` (0: not even one)."""
    npix = float(shape[0]) * shape[1]
    return int((mem_fraction * memory_gb * 1e9 - bytes_base * npix) // max(bytes_band * npix, 1.0))


def node_table(catalog: Table, bytes_band: float, bytes_base: float, npix_window: float, shape: tuple[int, int],
               n_bands: int, nodes: Sequence[tuple[str, int, float]], mem_fraction: float = 0.8) -> Table:
    """Per node (name, cores, memory in GB): bands at once, threads, expected peak (GB) and hours on `shape`."""
    npix = float(shape[0]) * shape[1]
    measured = np.asarray(catalog["threads"])
    rows = []
    for name, cores, mem in nodes:
        fit = bands_that_fit(bytes_band, bytes_base, shape, mem, mem_fraction)
        if fit < 1:
            log.warning("%s: one band in flight needs %.0f GB on top of %.0f GB, more than %.0f%% of %.0f GB", name,
                        bytes_band * npix / 1e9, bytes_base * npix / 1e9, 100 * mem_fraction, mem)
        bands_at_once = max(1, min(int(cores), n_bands, fit))
        use = measured[measured <= cores].max() if (measured <= cores).any() else measured.min()
        sec = float(np.min(catalog["seconds"][measured == use]))
        rows.append((name, int(cores), float(mem), bands_at_once, int(cores),
                     (bytes_base + bands_at_once * bytes_band) * npix / 1e9, sec * npix / npix_window / 3600, int(use)))
    return Table(rows=rows, names=("node", "cores", "memory_gb", "band_threads", "threads", "peak_gb", "hours",
                                   "timed_threads"))


def run_bench(bands: Bands, bank: Sequence[Template], cfg: DetectConfig = DetectConfig(),
              seg_cfg: SegmentConfig = SegmentConfig(), size: int = 4096,
              nodes: Sequence[tuple[str, int, float]] | None = None, strip_pixels: Sequence[int] = STRIP_PIXELS,
              threads: Sequence[int] | None = None) -> Bench:
    """The benchmark on one window of `bands` (the whole image if not larger) and the recommendations for all of it.
    nodes: (name, cores, memory GB) to advise for; default this machine (SLURM_CPUS_PER_TASK and SLURM_MEM_PER_NODE,
    else its CPUs and memory). threads: those make_catalog is timed at (default 1, 2, 4, ... up to the CPUs); the
    strip sizes are timed at the largest."""
    from onecat.noiseqa import qa_windows
    from onecat.templates import covered_bank

    (r, c), = qa_windows(bands, size, 1)
    win = bands.window(r, min(r + size, bands.shape[0]), c, min(c + size, bands.shape[1]))
    bank = covered_bank(list(bank), win.coverage(), cfg.min_coverage)
    npix_win = float(win.shape[0]) * win.shape[1]
    log.info("benchmark window rows %d-%d, columns %d-%d of %s px: %d bands, %d templates", r, r + win.shape[0], c,
             c + win.shape[1], bands.shape, len(bands.names), len(bank))
    p1 = time_catalog(win, bank, cfg, seg_cfg, 1, 1, trace=True)[1]
    p2 = time_catalog(win, bank, cfg, seg_cfg, 1, 2, trace=True)[1]
    bytes_band = max(p2 - p1, 0.0) / npix_win
    bytes_base = max(p1 / npix_win - bytes_band, 0.0)
    log.info("memory: %.0f bytes per pixel per band in flight, %.0f bytes per pixel for the rest", bytes_band,
             bytes_base)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    slurm = os.environ.get("SLURM_MEM_PER_NODE")
    here_gb = float(slurm) / 1024 if slurm else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    here_bands = max(1, min(len(bands.names), bands_that_fit(bytes_band, bytes_base, bands.shape, here_gb)))
    rows = []
    for n in doubling(cpus) if threads is None else sorted(set(threads)):
        sec = time_catalog(win, bank, cfg, seg_cfg, n, min(n, here_bands))[0]
        rows.append((n, min(n, here_bands), sec))
        log.info("make_catalog on the window: %d threads, %d bands at once: %.1f s", n, min(n, here_bands), sec)
    catalog = Table(rows=rows, names=("threads", "band_threads", "seconds"))
    top = int(catalog["threads"].max())
    scan = DetectionImage.build(win, bank, cfg)
    strips = time_strips(win, bank, scan, cfg, top, strip_pixels)
    strip_rows = int(max(16, round(float(strips["strip_pixels"][np.argmin(strips["seconds"])]) / bands.shape[1])))
    table = node_table(catalog, bytes_band, bytes_base, npix_win, tuple(bands.shape), len(bands.names),
                       nodes or [("this machine", cpus, here_gb)])
    for row in table:
        log.info("%s (%d cores, %.0f GB): ONECAT_BAND_THREADS=%d ONECAT_THREADS=%d, peak %.0f GB, about %.1f h "
                 "(timed at %d threads); strip_rows %d", row["node"], row["cores"], row["memory_gb"],
                 row["band_threads"], row["threads"], row["peak_gb"], row["hours"], row["timed_threads"], strip_rows)
    return Bench(catalog=catalog, strips=strips, nodes=table, window=(r, c, win.shape[0], win.shape[1]),
                 bytes_band=bytes_band, bytes_base=bytes_base, shape=tuple(bands.shape), strip_rows=strip_rows)


def write_bench(b: Bench, out: str | Path) -> list[Path]:
    """bench.json (everything, with the recommendations) and bench_nodes.ecsv in `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(b.to_json(), indent=1, default=float))
    b.nodes.write(out / "bench_nodes.ecsv", overwrite=True)
    return [out / "bench.json", out / "bench_nodes.ecsv"]

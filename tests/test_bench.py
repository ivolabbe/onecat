"""The benchmark of a detection run and its recommendations per node (onecat.bench)."""
import json

import numpy as np
import pytest
from astropy.table import Table

from onecat import Bands, DetectConfig, default_bank
from onecat.bench import doubling, node_table, run_bench, write_bench

NAMES = ("f277w", "f356w", "f444w")


def test_node_table_fits_the_bands_in_memory_and_scales_the_time():
    catalog = Table({"threads": [1, 2, 4], "band_threads": [1, 2, 4], "seconds": [40.0, 22.0, 13.0]})
    shape = (25344, 34560)
    npix = 25344.0 * 34560
    t = node_table(catalog, 64.0, 200.0, 4096.0**2, shape, 29, [("small", 64, 256.0), ("large", 64, 1030.0)])
    small, large = t[0], t[1]
    assert small["band_threads"] == 1 and small["threads"] == 64   # 0.8 x 256 GB holds the base, not a second band
    assert large["band_threads"] == int((0.8 * 1030e9 - 200 * npix) // (64 * npix)) == 11
    assert large["peak_gb"] == pytest.approx((200 + 11 * 64) * npix / 1e9)
    assert large["timed_threads"] == 4                             # the largest measured at or below 64 cores
    assert large["hours"] == pytest.approx(13.0 * npix / 4096**2 / 3600)
    assert node_table(catalog, 1.0, 1.0, 4096.0**2, shape, 29, [("huge", 64, 4000.0)])["band_threads"][0] == 29
    assert doubling(64) == [1, 2, 4, 8, 16, 32, 64] and doubling(6) == [1, 2, 4, 6] and doubling(1) == [1]


def test_run_bench_on_a_small_image(tmp_path):
    rng = np.random.default_rng(5)
    n = 256
    regions = np.zeros((n, n), np.int32)
    regions[:, n // 2:] = 1
    wht = np.ones((n, n), np.float32)
    yy, xx = np.mgrid[:n, :n]
    src = np.zeros((n, n), np.float32)
    for y, x, f in zip(rng.uniform(10, n - 10, 60), rng.uniform(10, n - 10, 60), rng.uniform(20, 200, 60), strict=True):
        src += (f / (2 * np.pi * 1.5**2) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.5**2))).astype(np.float32)
    bands = Bands.from_arrays({b: rng.normal(size=(n, n)).astype(np.float32) + src for b in NAMES},
                              whts={b: wht for b in NAMES}, regions={b: regions for b in NAMES})
    res = run_bench(bands, default_bank(NAMES), DetectConfig(null_draws=400, region_min_pixels=2000), size=128,
                    nodes=[("node", 8, 16.0)], strip_pixels=(2**12, 2**14), threads=(1, 2))
    assert res.window[2:] == (128, 128)
    assert list(res.catalog["threads"]) == [1, 2] and np.all(res.catalog["seconds"] > 0)
    assert res.nodes["threads"][0] == 8
    assert res.bytes_band >= 0 and res.bytes_base > 0
    assert len(res.strips) == 2 and res.strip_rows >= 16
    assert 1 <= res.nodes["band_threads"][0] <= 3
    paths = write_bench(res, tmp_path)
    doc = json.loads(paths[0].read_text())
    assert doc["nodes"][0]["node"] == "node" and doc["strip_rows"] == res.strip_rows

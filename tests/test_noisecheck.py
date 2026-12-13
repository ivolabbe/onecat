"""Noise and background checks per exposure region (onecat.noisecheck)."""
import json

import numpy as np
import pytest
from scipy.ndimage import uniform_filter

from onecat import Bands, DetectConfig, default_bank
from onecat.noisecheck import (
    NoiseCheckConfig,
    band_noise,
    detection_noise,
    joint_regions,
    region_stats,
    run,
    tile_labels,
)
from onecat.significance import gaussian_kernel

NAMES = ("f356w", "f444w")


def quadrant_mock(seed: int = 2, n: int = 512, correlated: bool = True):
    """Four exposure regions (quadrants) of the same weight whose noise differs (the UDS F250M case), pixel noise
    correlated over 3 px when `correlated`."""
    rng = np.random.default_rng(seed)
    wht = np.full((n, n), 4.0, np.float32)
    regions = np.zeros((n, n), np.int64)
    regions[n // 2:, :] = 1
    regions[:, n // 2:] += 2
    true = np.array([1.0, 1.3, 1.1, 0.9])
    z = rng.normal(size=(n, n))
    if correlated:
        z = uniform_filter(z, 3) * 3.0                       # unit pixel variance
    return (z * true[regions] / np.sqrt(wht)).astype(np.float32), wht, regions


def test_region_stats_recovers_width_and_offset_per_region():
    rng = np.random.default_rng(1)
    labels = np.repeat(np.arange(3), 20000).reshape(300, 200)
    sigma, mu = np.array([1.0, 2.0, 0.5]), np.array([0.0, 0.2, -0.05])
    values = rng.normal(size=labels.shape) * sigma[labels] + mu[labels] * sigma[labels]
    values[labels == 0] += np.where(rng.random((labels == 0).sum()) < 0.05, 30.0, 0.0)   # sources: upper half only
    s = region_stats(values, labels, np.ones(labels.shape, bool), min_pixels=1000)
    assert s.ids.tolist() == [0, 1, 2]
    assert np.allclose(s.width, sigma, rtol=0.03)                 # the sources of region 0 do not widen it
    assert np.allclose(s.offset[1:], mu[1:], atol=0.03)
    assert region_stats(values, labels, labels != 2, min_pixels=1000).ids.tolist() == [0, 1]
    painted = s.paint(labels, s.width)
    assert painted[0, 0] == pytest.approx(s.width[0]) and painted.dtype == np.float32


def test_joint_regions_labels_every_combination_and_never_overflows():
    a = np.array([[0, 0, 1, 1]] * 2)
    b = np.array([[0, 1, 1, -1], [0, 1, 1, 1]])
    j = joint_regions([a, b])
    assert j[0, 3] == -1 and len(np.unique(j[j >= 0])) == 3
    rng = np.random.default_rng(0)
    maps = [rng.integers(0, 200, (50, 50)) for _ in range(20)]            # 200^20 codes: overflow without relabeling
    assert len(np.unique(joint_regions(maps))) == 2500


def test_tile_labels():
    t = tile_labels((5, 7), 4)
    assert t[0, 0] == 0 and t[0, 4] == 1 and t[4, 0] == 2 and t.max() == 3


def test_band_noise_region_model_flattens_the_exposure_steps():
    """Steps of 0.9-1.3 between regions of equal weight: the weight models keep them, the region model gives width 1
    in every region at the kernel scale, with kappa of the correlated noise included."""
    sci, wht, regions = quadrant_mock()
    bn = band_noise(sci, wht, regions, gaussian_kernel(4.0), mask_sigma=5.0, min_pixels=5000, tile=128)  # pure noise:
    s = {m: st.summary() for m, st in bn.stats.items()}                                          # no mask bias
    assert s["weight"]["width_rms_pct"] > 10
    assert s["weight_corr"]["width_rms_pct"] > 10
    assert s["regions"]["width_rms_pct"] < 2
    assert s["regions"]["width_median"] == pytest.approx(1.0, abs=0.03)
    assert bn.params["weight_corr"]["kappa"] > 1.5                # correlated over 3 px
    assert s["weight"]["width_median"] > 1.5                      # no kappa: too narrow a noise
    assert abs(s["regions"]["offset_mean"]) < 0.02
    assert bn.tiles is not None and len(bn.tiles.ids) == 16
    assert 0.5 < bn.stat["regions"]["width_pct"] < 3 and bn.stat["tiles"]["offset"] > bn.stat["regions"]["offset"]


def test_a_3_sigma_mask_biases_the_offset_of_pure_noise_by_minus_0_024():
    """The number quoted in the module docstring: masking positive peaks only shifts the median of what is left."""
    from onecat.noisecheck import blank_sky, smoothed_snr

    n = 2048
    z = smoothed_snr(np.random.default_rng(0).normal(size=(n, n)).astype(np.float32), np.ones((n, n), np.float32),
                     gaussian_kernel(4.0))
    cov = np.ones((n, n), bool)
    one = np.zeros((n, n), np.int64)
    off3 = region_stats(z, one, blank_sky(z, cov, 3.0, unit=1.0), 1000).offset[0]
    off5 = region_stats(z, one, blank_sky(z, cov, 5.0, unit=1.0), 1000).offset[0]
    assert off3 == pytest.approx(-0.024, abs=0.005)
    assert abs(off5) < 0.005


def test_band_noise_without_a_region_map_skips_the_region_model(caplog):
    sci, wht, _ = quadrant_mock(n=256, correlated=False)
    with caplog.at_level("WARNING", logger="onecat.noisecheck"):
        bn = band_noise(sci, wht, None, gaussian_kernel(4.0), min_pixels=2000, tile=0)
    assert set(bn.stats) == {"weight", "weight_corr", "aperpy"} and bn.tiles is None
    assert "model 'regions' skipped" in caplog.text


def step_bands(n: int = 320, step: float = 1.4):
    rng = np.random.default_rng(3)
    regions = np.zeros((n, n), np.int64)
    regions[:, n // 2:] = 1
    sigma = np.where(regions == 1, step, 1.0)
    scis = {b: (rng.normal(size=(n, n)) * sigma).astype(np.float32) for b in NAMES}
    whts = {b: np.ones((n, n), np.float32) for b in NAMES}
    return Bands.from_arrays(scis, whts=whts, regions={b: regions for b in NAMES}), regions


def test_detection_noise_region_model_gives_unit_width_in_both_halves():
    bands, regions = step_bands()
    cfg = DetectConfig(null_draws=100, region_min_pixels=5000)
    bank = default_bank(NAMES)
    joint = joint_regions([regions, regions])
    out = {m: detection_noise(bands, bank, cfg, m, joint, min_pixels=3000) for m in ("weight", "regions")}
    w_weight = out["weight"].stats.width
    w_regions = out["regions"].stats.width
    assert w_weight[1] / w_weight[0] > 1.25                       # the step the weights do not show
    assert w_regions[1] / w_regions[0] == pytest.approx(1.0, abs=0.06)
    assert set(out["regions"].false) == {4.0, 5.0}
    assert out["regions"].summary()["false_groups"]["5"] <= out["weight"].summary()["false_groups"]["5"]


def test_run_writes_the_tables_and_figures_from_a_cached_section(tmp_path):
    """A section cache with sci, wht and region maps needs no mosaics (the mosaic paths do not exist here)."""
    pytest.importorskip("matplotlib")
    bands, regions = step_bands(n=256)
    cache = tmp_path / "cache"
    cache.mkdir()
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        np.save(cache / f"{b}_sci.npy", sci)
        np.save(cache / f"{b}_wht.npy", wht)
        np.save(cache / f"{b}_regions.npy", regions)
    toml = tmp_path / "check.toml"
    toml.write_text("""name = "mock"
out = "out"
cache = "cache"
[data]
sci = "/nowhere/{key}_sci.fits"
wht = "/nowhere/{key}_wht.fits"
regions = "/nowhere/{key}_regions.geojson"
region = [0, 0, 256, 256]
[data.bands]
f356w = "f356w"
f444w = "f444w"
[check]
min_pixels = 2000
tile = 64
[detect]
null_draws = 100
region_min_pixels = 2000
""")
    cfg = NoiseCheckConfig.load(toml)
    res = run(cfg)
    out = tmp_path / "out"
    for f in ("noise_check.json", "regions.ecsv", "band_width.png", "band_offset.png", "detection.png"):
        assert (out / f).exists(), f
    assert json.loads((out / "noise_check.json").read_text())["models"] == ["weight", "weight_corr", "aperpy", "regions"]
    assert res["band_noise"]["f356w"]["regions"]["width_rms_pct"] < res["band_noise"]["f356w"]["weight"]["width_rms_pct"]
    assert set(res["detection_noise"]) == {"weight", "weight_corr", "aperpy", "regions"}
    with pytest.raises(ValueError, match="unknown"):
        toml.write_text(toml.read_text().replace("tile = 64", "tiles = 64"))
        NoiseCheckConfig.load(toml)

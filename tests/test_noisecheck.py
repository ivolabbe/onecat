"""Noise and background checks per exposure region (onecat.noisecheck)."""
import json

import numpy as np
import pytest
from scipy.ndimage import uniform_filter

from onecat import Bands, DetectConfig, default_bank
from onecat.noisecheck import (
    MODELS,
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
    values[labels == 0] += np.where(rng.random((labels == 0).sum()) < 0.02, 30.0, 0.0)   # sources: upper half only
    s = region_stats(values, labels, np.ones(labels.shape, bool), min_pixels=1000)
    assert s.ids.tolist() == [0, 1, 2]
    assert np.allclose(s.width, sigma, rtol=0.03)                 # 2% of unmasked sources widen it by about 1.5%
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
    """Steps of 0.9-1.3 between regions of equal weight: the weight models keep them; overlap regions at the pixel
    scale flatten them, but z is too wide by kappa; at the kernel scale every region has width 1."""
    sci, wht, regions = quadrant_mock()
    models = ("weight", "aperpy", "weight_classes", "overlap_regions@pixel", "overlap_regions")
    bn = band_noise(sci, wht, regions, gaussian_kernel(4.0), models, mask_sigma=5.0, min_pixels=5000, tile=128,
                    fit_min_pixels=5000)                                    # pure noise: no mask bias
    s = {m: st.summary() for m, st in bn.stats.items()}
    assert s["weight"]["width_rms_pct"] > 10
    assert s["aperpy"]["width_rms_pct"] > 10                           # one weight class for four noise levels
    assert s["weight_classes"]["width_rms_pct"] > 10
    assert s["weight_classes"]["width_median"] == pytest.approx(1.0, abs=0.05)     # kernel scale: calibrated on average
    assert s["overlap_regions@pixel"]["width_rms_pct"] < 2 * bn.stat["regions"]["width_pct"]
    assert s["overlap_regions@pixel"]["width_median"] > 1.5            # pixel scale: no correlations
    r = s["overlap_regions"]
    assert r["width_rms_pct"] < 2 * bn.stat["regions"]["width_pct"]    # fit on half A, score on half B: ~1.4x
    assert r["width_median"] == pytest.approx(1.0, abs=0.03)
    assert s["weight"]["width_median"] > 1.5                      # correlated over 3 px: too narrow a noise
    assert abs(r["offset_mean"]) < 0.02
    assert set(bn.tiles) == set(bn.stats) and len(bn.tiles["overlap_regions"].ids) == 16
    g = bn.summary["overlap_regions"]
    assert g["width_p16"] == pytest.approx(1.0, abs=0.05) and abs(g["offset_median"]) < 0.05
    assert g["width_mad"] == pytest.approx(g["width_p16"], rel=0.03) and g["below_5_vs_gauss"] < 50
    assert 0.5 < bn.stat["regions"]["width_pct"] < 3 and bn.stat["tiles"]["offset"] > bn.stat["regions"]["offset"]


def test_band_noise_without_a_region_map_is_one_region(caplog):
    sci, wht, _ = quadrant_mock(n=256, correlated=False)
    with caplog.at_level("WARNING", logger="onecat.noisecheck"):
        bn = band_noise(sci, wht, None, gaussian_kernel(4.0), min_pixels=2000, tile=0, fit_min_pixels=2000)
    assert set(bn.stats) == set(MODELS) and not bn.tiles
    assert all(len(s.ids) == 1 for s in bn.stats.values())
    assert "no exposure region map" in caplog.text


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
    out = {m: detection_noise(bands, bank, cfg, m, joint, min_pixels=3000) for m in ("weight", "overlap_regions")}
    w_weight = out["weight"].stats.width
    w_regions = out["overlap_regions"].stats.width
    assert w_weight[1] / w_weight[0] > 1.25                       # the step the weights do not show
    assert w_regions[1] / w_regions[0] == pytest.approx(1.0, abs=0.06)
    assert set(out["overlap_regions"].false) == {4.0, 5.0}
    assert out["overlap_regions"].summary()["false_groups"]["5"] <= out["weight"].summary()["false_groups"]["5"]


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
    for f in ("noise_check.json", "regions.ecsv", "stats.md", "band_width.png", "band_offset.png", "maps.png",
              "detection.png"):
        assert (out / f).exists(), f
    assert json.loads((out / "noise_check.json").read_text())["models"] == list(MODELS)
    bn = res["band_noise"]["f356w"]
    assert bn["overlap_regions"]["width_rms_pct"] < bn["weight"]["width_rms_pct"]
    assert set(res["detection_noise"]) == set(MODELS) and set(MODELS) <= set(bn)
    assert "below -5 / Gaussian" in (out / "stats.md").read_text()
    with pytest.raises(ValueError, match="unknown"):
        toml.write_text(toml.read_text().replace("tile = 64", "tiles = 64"))
        NoiseCheckConfig.load(toml)


def test_threshold_for_false_finds_the_count_on_pure_noise():
    from onecat.noisecheck import _groups, threshold_for_false

    rng = np.random.default_rng(8)
    neg = uniform_filter(rng.normal(size=(400, 400)), 3) * 3.0
    valid = np.ones(neg.shape, bool)
    t = threshold_for_false(neg, valid, 10, min_area=3)
    assert _groups((neg > t) & valid, 3)[0] <= 10 < _groups((neg > t - 0.05) & valid, 3)[0]


def test_mock_run_scores_every_model_against_the_true_sources(tmp_path):
    """[mock]: the noise of a cached section, learned and redrawn with sources of known position; four mock bands
    from two data bands; every model gets false groups against the truth and its negated-G estimate."""
    bands, regions = step_bands(n=256)
    cache = tmp_path / "cache"
    cache.mkdir()
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        np.save(cache / f"{b}_sci.npy", sci)
        np.save(cache / f"{b}_wht.npy", wht)
        np.save(cache / f"{b}_regions.npy", regions)
    toml = tmp_path / "mock.toml"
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
models = ["weight", "overlap_regions", "overlap_regions+sky"]
[detect]
null_draws = 100
region_min_pixels = 2000
[mock]
bands = ["f277w", "f356w", "f410m", "f444w"]
target = 10
""")
    res = run(NoiseCheckConfig.load(toml))
    assert (tmp_path / "out" / "mock.md").exists()
    assert res["mock_bands"] == ["f277w", "f356w", "f410m", "f444w"] and res["real_sources"] > 50
    for m in ("weight", "overlap_regions", "overlap_regions+sky"):
        r = res["models"][m]
        assert r["recovered"][4.0] > 0 and r["equal_false"]["target"] == 10 and r["equal_false"]["false"] <= 10
    assert abs(res["models"]["overlap_regions+sky"]["noise"]["offset_median"]) < 0.1


def test_noise_model_names():
    from onecat.noisecheck import NoiseModel

    m = NoiseModel.parse("weight_classes@pixel+sky")
    assert (m.noise, m.scale, m.sky) == ("weight_classes", "pixel", True)
    assert m.detect(DetectConfig()).noise_scale == "pixel"
    for bad in ("regions", "aperpy@pixel", "weight+sky", "overlap_regions@native"):
        with pytest.raises(ValueError):
            NoiseModel.parse(bad)

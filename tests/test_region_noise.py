"""Noise factors per exposure region in the detection step (DetectConfig.noise = "regions", Bands.regions)."""
from dataclasses import replace

import numpy as np
import pytest

from onecat import Bands, DetectConfig, DetectionImage, NoiseFactors, default_bank, rescaled_rms
from onecat.io import read_detection, write_detection

NAMES = ("f277w", "f356w", "f444w")


def step_bands(seed: int = 3, n: int = 400, step: float = 1.4) -> tuple[Bands, np.ndarray]:
    """Three bands of unit weight whose noise is `step` times higher in the right half: two sets of exposures of the
    same weight (the UDS F250M case). The region map marks the halves."""
    rng = np.random.default_rng(seed)
    regions = np.zeros((n, n), np.int64)
    regions[:, n // 2:] = 1
    sigma = np.where(regions == 1, step, 1.0)
    scis = {b: (rng.normal(size=(n, n)) * sigma).astype(np.float32) for b in NAMES}
    whts = {b: np.ones((n, n), np.float32) for b in NAMES}
    return Bands.from_arrays(scis, whts=whts, regions={b: regions for b in NAMES}), regions


def half_widths(g: np.ndarray, n: int) -> tuple[float, float]:
    """Robust width (MAD) of G in the left and right halves, 30 px away from the edges and the step."""
    mad = lambda a: 1.4826 * float(np.median(np.abs(a - np.median(a))))
    return mad(g[30:-30, 30:n // 2 - 30]), mad(g[30:-30, n // 2 + 30:-30])


def test_rescaled_rms_takes_the_factor_of_each_exposure_region():
    nf = NoiseFactors(np.array([]), np.array([2.0]), region_factors=np.array([1.0, 1.5]))
    wht = np.full((4, 4), 4.0, np.float32)
    reg = np.array([[0, 0, 1, 1]] * 3 + [[-1, -1, -1, -1]])
    rms = rescaled_rms(wht, nf, reg)
    assert np.allclose(rms[0], [0.5, 0.5, 0.75, 0.75])
    assert np.allclose(rms[3], 1.0)                                # outside every region: factors[0]
    with pytest.raises(ValueError, match="region map"):
        rescaled_rms(wht, nf)


def test_bands_check_their_region_maps():
    bands, regions = step_bands(n=64)
    assert np.array_equal(bands.region_window(0, 10, 20), regions[10:20])
    with pytest.raises(ValueError, match="one shape"):
        Bands.from_arrays({"f444w": np.zeros((8, 8))}, whts={"f444w": np.ones((8, 8))}, regions={"f444w": np.zeros((4, 4))})
    with pytest.raises(ValueError, match="not given"):
        Bands.from_arrays({"f444w": np.zeros((8, 8))}, whts={"f444w": np.ones((8, 8))}, regions={"f356w": np.zeros((8, 8))})


def test_region_noise_flattens_a_noise_step_the_weights_do_not_show():
    """With one factor per weight class (all weights equal: one class) G is 30-40% wider where the noise is 1.4 times
    higher; with one factor per exposure region both halves have the same width."""
    n = 400
    bands, _ = step_bands(n=n)
    bank = default_bank(NAMES)
    cfg = DetectConfig(null_draws=200)
    widths = {}
    for noise in ("rms_corr", "regions"):
        det = DetectionImage.build(bands, bank, replace(cfg, noise=noise, region_min_pixels=5000))
        widths[noise] = half_widths(det.g, n)
    left, right = widths["rms_corr"]
    assert right / left > 1.25
    left, right = widths["regions"]
    assert right / left == pytest.approx(1.0, abs=0.06)


def test_region_factors_survive_writing_and_reading(tmp_path):
    bands, _ = step_bands(n=200)
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(noise="regions", null_draws=100,
                                                                        region_min_pixels=2000))
    assert det.noise[0].region_factors is not None
    write_detection(det, tmp_path / "det.fits")
    back = read_detection(tmp_path / "det.fits")
    for a, b in zip(det.noise, back.noise, strict=True):
        assert np.allclose(a.region_factors, b.region_factors) and np.allclose(a.factors, b.factors)

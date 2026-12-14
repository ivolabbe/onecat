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
    """With the weight map alone (all weights equal) G is 30-40% wider where the noise is 1.4 times higher; with one
    factor per exposure region both halves have the same width."""
    n = 400
    bands, _ = step_bands(n=n)
    bank = default_bank(NAMES)
    cfg = DetectConfig(null_draws=200)
    widths = {}
    for noise in ("weight", "regions"):
        det = DetectionImage.build(bands, bank, replace(cfg, noise=noise, region_min_pixels=5000))
        widths[noise] = half_widths(det.g, n)
    left, right = widths["weight"]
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


def offset_bands(n: int = 400, step: float = 0.6) -> tuple[Bands, np.ndarray]:
    """step_bands without the noise step and with a background step of `step` pixel sigma in the right half."""
    bands, regions = step_bands(n=n, step=1.0)
    scis = {b: bands.read_band(i)[0] + np.where(regions == 1, step, 0.0).astype(np.float32)
            for i, b in enumerate(bands.names)}
    whts = {b: bands.read_band(i)[1] for i, b in enumerate(bands.names)}
    return Bands.from_arrays(scis, whts=whts, regions={b: regions for b in NAMES}), regions


def test_subtract_sky_removes_the_sky_of_every_region_from_every_build(tmp_path):
    """A sky of 0.6 pixel sigma (about 2.7 sigma of a 4 px kernel S/N) in the right half: the region levels recover
    it, and data, negated and window builds and the stored meta all subtract it."""
    n = 400
    bands, _ = offset_bands(n=n)
    bank = default_bank(NAMES)
    cfg = DetectConfig(noise="regions", null_draws=100, region_min_pixels=5000)
    plain = DetectionImage.build(bands, bank, replace(cfg, subtract_sky=False))
    det = DetectionImage.build(bands, bank, cfg)
    sky = [nf.region_sky for nf in det.noise]
    assert all(s[1] == pytest.approx(0.6, abs=0.03) and abs(s[0]) < 0.03 for s in sky)   # science units
    med = lambda g, sl: float(np.median(g[30:-30, sl]))
    left, right = slice(30, n // 2 - 30), slice(n // 2 + 30, -30)
    assert med(plain.g, right) - med(plain.g, left) > 1.5                               # the step in G
    assert abs(med(det.g, right) - med(det.g, left)) < 0.1                              # gone
    neg = DetectionImage.build(bands, bank, cfg, negate=True, like=det)
    assert abs(med(neg.g, right) - med(neg.g, left)) < 0.1
    win = DetectionImage.build(bands.window(100, 300, 150, 350), bank, like=det)        # an injection window
    assert np.allclose(win.g[20:-20, 20:-20], det.g[120:280, 170:330], atol=1e-4)
    write_detection(det, tmp_path / "det.fits")
    back = read_detection(tmp_path / "det.fits")
    assert all(np.allclose(a.region_sky, b.region_sky) for a, b in zip(det.noise, back.noise, strict=True))


TEN = ("f090w", "f115w", "f150w", "f200w", "f250m", "f277w", "f335m", "f356w", "f410m", "f444w")


def test_a_sky_that_every_band_shares_adds_up_in_g_unless_subtracted(caplog):
    """Ten bands of white noise, each with a sky of +0.05 sigma at the 4 px kernel scale (0.05 / 6.0 pixel sigma):
    G's median on blank sky is several times the band offset and warns; with the sky subtracted it is near 0."""
    n = 512
    rng = np.random.default_rng(5)
    kernel_gain = 6.0                                    # kernel S/N of a unit sky: 1 / ||K||_2 for FWHM 4 px
    scis = {b: (rng.normal(size=(n, n)) + 0.05 / kernel_gain).astype(np.float32) for b in TEN}
    whts = {b: np.ones((n, n), np.float32) for b in TEN}
    regions = {b: np.zeros((n, n), np.int64) for b in TEN}
    bands = Bands.from_arrays(scis, whts=whts, regions=regions)
    bank = default_bank(TEN)
    cfg = DetectConfig(noise="regions", null_draws=100, region_min_pixels=5000)
    with caplog.at_level("WARNING", logger="onecat.detimage"):
        plain = DetectionImage.build(bands, bank, replace(cfg, subtract_sky=False))
    assert "G: median" in caplog.text
    det = DetectionImage.build(bands, bank, cfg)
    inner = (slice(30, -30), slice(30, -30))
    assert float(np.median(plain.g[inner])) > 0.1                                  # 0.05 per band adds up
    assert abs(float(np.median(det.g[inner]))) < 0.03

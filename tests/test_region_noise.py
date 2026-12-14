"""Noise factors per exposure region in the detection step (DetectConfig.noise = "overlap_regions", Bands.regions)."""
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
    for noise in ("weight", "overlap_regions"):
        det = DetectionImage.build(bands, bank, replace(cfg, noise=noise, region_min_pixels=5000))
        widths[noise] = half_widths(det.g, n)
    left, right = widths["weight"]
    assert right / left > 1.25
    left, right = widths["overlap_regions"]
    assert right / left == pytest.approx(1.0, abs=0.06)


def test_region_factors_survive_writing_and_reading(tmp_path):
    bands, _ = step_bands(n=200)
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(noise="overlap_regions", null_draws=100,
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
    cfg = DetectConfig(noise="overlap_regions", null_draws=100, region_min_pixels=5000)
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
    cfg = DetectConfig(noise="overlap_regions", null_draws=100, region_min_pixels=5000)
    with caplog.at_level("WARNING", logger="onecat.detimage"):
        plain = DetectionImage.build(bands, bank, replace(cfg, subtract_sky=False))
    assert "G: median" in caplog.text
    det = DetectionImage.build(bands, bank, cfg)
    inner = (slice(30, -30), slice(30, -30))
    assert float(np.median(plain.g[inner])) > 0.1                                  # 0.05 per band adds up
    assert abs(float(np.median(det.g[inner]))) < 0.03


def class_bands(n: int = 400, step: float = 1.4, sky: float = 0.0) -> Bands:
    """Three bands whose right half has half the weight and `step` times the noise the weights give, plus a sky of
    `sky` (science units) there: two weight classes with their own noise factor and sky, and no region map."""
    rng = np.random.default_rng(11)
    right = np.zeros((n, n), bool)
    right[:, n // 2:] = True
    wht = np.where(right, 0.5, 1.0).astype(np.float32)
    sigma = np.where(right, step, 1.0) / np.sqrt(wht)
    scis = {b: (rng.normal(size=(n, n)) * sigma + np.where(right, sky, 0.0)).astype(np.float32) for b in NAMES}
    return Bands.from_arrays(scis, whts={b: wht for b in NAMES})


def test_weight_classes_flatten_a_noise_step_that_follows_the_weight():
    """The low-weight half is 1.4 times noisier than its weight says: one factor per weight class flattens G, and the
    class sky (0.6 science units there, 1.8 sigma at the 4 px kernel) is subtracted."""
    n = 400
    bands = class_bands(n=n, sky=0.6)
    bank = default_bank(NAMES)
    cfg = DetectConfig(noise="weight_classes", null_draws=200, region_min_pixels=5000)
    det = DetectionImage.build(bands, bank, cfg)
    nf = det.noise[0]
    assert len(nf.thresholds) == 1 and nf.region_factors is None
    assert nf.factors[0] / nf.factors[1] == pytest.approx(1.4, rel=0.05)              # class 0: the low weights
    assert nf.region_sky[0] == pytest.approx(0.6, abs=0.05) and abs(nf.region_sky[1]) < 0.03
    left, right = half_widths(det.g, n)
    assert right / left == pytest.approx(1.0, abs=0.06)
    med = lambda g, sl: float(np.median(g[30:-30, sl]))
    assert abs(med(det.g, slice(n // 2 + 30, -30)) - med(det.g, slice(30, n // 2 - 30))) < 0.1


def test_kernel_scale_includes_the_pixel_correlation_that_the_pixel_scale_misses():
    """Band 0 has correlated pixels (white noise smoothed by a 1 px Gaussian, rescaled to unit pixel rms), the others
    white pixels. At the pixel scale every band gets factor 1; at the kernel scale band 0 gets kappa, about 2."""
    from scipy.ndimage import gaussian_filter

    n = 400
    rng = np.random.default_rng(13)
    scis = {b: rng.normal(size=(n, n)).astype(np.float32) for b in NAMES}
    c = gaussian_filter(rng.normal(size=(n, n)), 1.0)
    scis[NAMES[0]] = (c / c.std()).astype(np.float32)
    bands = Bands.from_arrays(scis, whts={b: np.ones((n, n), np.float32) for b in NAMES})
    bank = default_bank(NAMES)
    f = {}
    for scale in ("pixel", "kernel"):
        det = DetectionImage.build(bands, bank, DetectConfig(noise="overlap_regions", noise_scale=scale,
                                                             null_draws=100, region_min_pixels=5000))
        f[scale] = np.array([nf.factors[0] for nf in det.noise])
    assert np.allclose(f["pixel"], 1.0, atol=0.03)
    assert np.allclose(f["kernel"][1:], 1.0, atol=0.05)
    assert f["kernel"][0] > 1.6


def test_aperpy_noise_takes_aperpys_factors():
    from onecat import aperpy_factors

    bands = class_bands(n=300)
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(noise="aperpy", null_draws=100))
    for i, nf in enumerate(det.noise):
        ref = aperpy_factors(*bands.read_band(i), 2)
        assert np.allclose(nf.factors, ref.factors) and np.allclose(nf.thresholds, ref.thresholds)
    assert det.noise[0].region_sky is None


def test_texp_classes_take_the_factor_and_sky_of_their_exposure_time_class_per_overlap_region():
    """Four overlap regions with exposure times 100, 100, 400, 400 s and the same weight: the 400 s regions are 1.3 x
    noisier than the weights say and have a sky of 0.2. Two texp classes; every region takes its class's factor."""
    n = 400
    rng = np.random.default_rng(17)
    regions = np.zeros((n, n), np.int64)
    regions[:, n // 2:] = 2
    regions[n // 2:] += 1                                  # 0, 1: left (100 s); 2, 3: right (400 s)
    texp = np.where(regions >= 2, 400.0, 100.0).astype(np.float32)
    sigma = np.where(regions >= 2, 1.3, 1.0)
    scis = {b: (rng.normal(size=(n, n)) * sigma + np.where(regions >= 2, 0.2, 0.0)).astype(np.float32) for b in NAMES}
    bands = Bands.from_arrays(scis, whts={b: np.ones((n, n), np.float32) for b in NAMES},
                              regions={b: regions for b in NAMES}, texp={b: texp for b in NAMES})
    cfg = DetectConfig(noise="texp_classes", null_draws=100, region_min_pixels=5000)
    det = DetectionImage.build(bands, default_bank(NAMES), cfg)
    rf, sky = det.noise[0].region_factors, det.noise[0].region_sky
    assert rf[0] == rf[1] and rf[2] == rf[3] and rf[2] / rf[0] == pytest.approx(1.3, abs=0.05)
    assert sky[2] == pytest.approx(0.2, abs=0.03) and abs(sky[0]) < 0.03
    left, right = half_widths(det.g, n)
    assert right / left == pytest.approx(1.0, abs=0.06)
    win = DetectionImage.build(bands.window(100, 300, 150, 350), default_bank(NAMES), like=det)
    assert np.allclose(win.g[20:-20, 20:-20], det.g[120:280, 170:330], atol=1e-4)
    with pytest.raises(ValueError, match="exposure-time"):
        DetectionImage.build(Bands.from_arrays(scis, whts={b: np.ones((n, n), np.float32) for b in NAMES},
                                               regions={b: regions for b in NAMES}), default_bank(NAMES), cfg)

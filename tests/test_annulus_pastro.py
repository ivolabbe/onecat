"""Annulus contrast (legacypipe cutonaper) and p_astro from the negated-data purity."""
import numpy as np
import pytest

from onecat import DetectionImage, default_bank, detection_columns, segment
from onecat.catalog import annulus_contrast
from onecat.purity import pastro

from conftest import BANDS, mock_bands


def gauss(shape, x, y, amp, sigma):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))


def test_contrast_is_peak_minus_annulus_percentile():
    img = 2.0 + gauss((100, 100), 50, 50, 30.0, 1.5)              # blob negligible beyond r = 10
    c = annulus_contrast(img, np.array([50]), np.array([50]))
    assert c[0] == pytest.approx(30.0, abs=1e-9)

    rng = np.random.default_rng(21)
    noise = rng.normal(size=(100, 100))
    py, px = np.array([50, 30, 5]), np.array([50, 70, 50])
    yy, xx = np.mgrid[:100, :100]
    for y, x, c in zip(py, px, annulus_contrast(noise, py, px, 10, 20)):
        r2 = (yy - y) ** 2 + (xx - x) ** 2
        ring = noise[(r2 >= 100) & (r2 <= 400)]
        assert c == pytest.approx(noise[y, x] - np.percentile(ring, 16), abs=1e-12)


def test_contrast_is_small_on_the_wing_of_a_bright_source():
    shape = (160, 160)
    halo = gauss(shape, 60, 60, 50.0, 60.0)                        # extended wing, nearly flat over 20 px
    img = halo + gauss(shape, 80, 60, 2.0, 1.5)                   # a 2 sigma bump on it, 20 px out
    wing = annulus_contrast(img, np.array([60]), np.array([80]))[0]
    assert img[60, 80] > 45 and wing < 0.15 * img[60, 80]
    isolated = annulus_contrast(gauss(shape, 60, 60, 20.0, 1.5), np.array([60]), np.array([60]))[0]
    assert isolated == pytest.approx(20.0)


def test_contrast_is_nan_without_enough_annulus_pixels():
    img = np.full((30, 30), np.nan)
    img[15, 15] = 5.0
    assert np.isnan(annulus_contrast(img, np.array([15]), np.array([15]))[0])


def test_detection_columns_annulus_is_opt_in():
    rng = np.random.default_rng(22)
    sources = [(x, y, [20.0] * len(BANDS)) for x in (60, 140) for y in (60, 140)]
    bands, _ = mock_bands(rng, (200, 200), sources=sources)
    det = DetectionImage.build(bands, default_bank(BANDS))
    seg = segment(det.g, det.thresh_sigma)
    plain = detection_columns(seg.segmap, det, 3)
    assert plain.colnames == ["det_peak", "det_snr", "det_template", "det_flag", "use_det"]
    cols = detection_columns(seg.segmap, det, 3, annulus=(10.0, 20.0))
    assert cols.colnames == plain.colnames + ["det_contrast"]
    for name in plain.colnames:
        assert np.array_equal(cols[name], plain[name])
    peaks = [np.unravel_index(np.argmax(np.where(seg.segmap == i + 1, det.g, -np.inf)), det.g.shape)
             for i in range(len(seg))]
    py, px = np.array(peaks).T
    assert np.allclose(cols["det_contrast"], annulus_contrast(det.g, py, px, 10.0, 20.0), equal_nan=True)


def test_pastro_zero_where_negated_equals_data_and_one_when_bright():
    rng = np.random.default_rng(23)
    t = 4.0
    noise = t * np.exp(rng.exponential(0.15, 400))               # steep: almost all below 2 t
    real = t * 2.0 ** rng.uniform(1.5, 5, 300)                    # real sources above 2.8 t
    p = pastro(np.concatenate([noise, real]), noise, t)
    assert p(np.array([t * 1.05]))[0] == pytest.approx(0.0, abs=0.05)
    assert p(np.array([t * 4, t * 100]))[0] == pytest.approx(1.0)
    assert p(np.array([t * 100]))[0] == 1.0
    grid = t * 2.0 ** np.linspace(-1, 6, 200)
    assert np.all(np.diff(p(grid)) >= 0)
    assert np.all((p(grid) >= 0) & (p(grid) <= 1))


def test_pastro_is_non_decreasing_on_noisy_counts_and_one_above_the_bins():
    rng = np.random.default_rng(24)
    t = 4.0
    data = np.concatenate([t * np.exp(rng.exponential(0.3, 300)), t * 2.0 ** rng.uniform(0, 2.5, 60)])
    neg = t * np.exp(rng.exponential(0.3, 300))
    p = pastro(data, neg, t)
    grid = t * 2.0 ** np.linspace(0, 4, 300)
    assert np.all(np.diff(p(grid)) >= 0)
    assert p(np.array([t * 2.0**3.5]))[0] == 1.0                  # open bin: no negated detections
    assert np.isnan(p(np.array([np.nan]))[0])
    with pytest.raises(ValueError):
        pastro(np.array([]), np.array([100.0]), t)


def test_pastro_at_and_threshold_for_pastro():
    """Noise peaks fall steeply with det_snr, real sources follow a power law: p_astro rises through the target at a
    known threshold; the dynamic slice holds at least n_min negated detections; equal-count thresholds hit the count."""
    from onecat.purity import pastro_at, threshold_for_count, threshold_for_pastro

    rng = np.random.default_rng(0)
    neg = 3.0 + rng.exponential(0.25, 200_000)                  # false detections: density ~ exp(-4 (s - 3))
    real = 3.0 * (1 + rng.pareto(1.5, 20_000))                  # real sources: density ~ s^-2.5
    data = np.concatenate([real, 3.0 + rng.exponential(0.25, 200_000)])
    p, w, n = pastro_at(data, neg, 5.0, n_min=50)
    assert n >= 50 and 0.02 <= w <= 0.75 and 0.0 <= p <= 1.0
    s = np.linspace(3.5, 7.0, 2001)                              # true p_astro from the two densities
    dens_neg = 200_000 * 4 * np.exp(-4 * (s - 3))
    dens_real = 20_000 * 1.5 * 3.0 ** 1.5 * s ** -2.5
    p_true = dens_real / (dens_real + dens_neg)
    t_true = s[np.argmax(p_true >= 0.8)]
    t = threshold_for_pastro(data, neg, 0.8, 4.0)
    assert abs(t - t_true) < 0.08
    # one bright negated detection among many data detections does not move the threshold
    assert threshold_for_pastro(data, np.append(neg, 9.0), 0.8, 4.0) == pytest.approx(t, abs=1e-9)
    with pytest.raises(ValueError):
        threshold_for_pastro(np.array([5.0]), np.array([4.0, 6.0, 7.0]), 0.8)
    assert threshold_for_count(neg, 100) == pytest.approx(np.sort(neg)[-101], rel=1e-6)
    lo, hi = 5.0 * 10 ** (-0.2 * w), 5.0 * 10 ** (0.2 * w)                # the slice holds n negated detections
    assert ((neg >= lo) & (neg <= hi)).sum() == n
    assert (neg >= threshold_for_count(neg, 100)).sum() == 100

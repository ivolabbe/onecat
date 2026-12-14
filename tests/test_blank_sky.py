"""Scale-free blank sky, bad native pixels and the noise "overlap_regions" path on the noise mock (onecat.noisemock)."""
import numpy as np
import pytest

from onecat import Bands, DetectConfig, DetectionImage, default_bank
from onecat.noise import bad_pixel_cut, blank_sky, footprint_inner, lower_half_sigma, matched_snr
from onecat.noisemock import make_noise_mock


def test_lower_half_sigma_of_a_gaussian():
    v = np.random.default_rng(0).normal(3.0, 2.0, 200_000)
    med, w = lower_half_sigma(v)
    assert med == pytest.approx(3.0, abs=0.02) and w == pytest.approx(2.0, rel=0.01)


def test_blank_sky_is_scale_free_and_unbiased_on_correlated_noise():
    m = make_noise_mock(n=1024, source_density=0.0, bad_fraction=0.0)
    z = m.smoothed(m.native())
    truth = lower_half_sigma(z[m.inner])[1]
    bs = blank_sky(z, m.inner)
    assert bs.converged and bs.width == pytest.approx(truth, rel=0.005) and abs(bs.median) < 0.02
    big = blank_sky(z * np.float32(1e6), m.inner)                  # a weight map off by 1e12
    assert np.array_equal(big.mask, bs.mask) and big.width == pytest.approx(1e6 * bs.width, rel=1e-5)


def test_blank_sky_ignores_negative_junk_and_masks_sources():
    m = make_noise_mock(n=1024, source_density=0.0, bad_fraction=0.0)
    truth = lower_half_sigma(m.smoothed(m.noise)[m.inner])[1]
    junk = m.smoothed(m.native())
    rng = np.random.default_rng(5)
    for y, x in rng.integers(30, 994, (300, 2)):                   # 300 dips of -10 sigma, 5 px wide
        junk[y - 6:y + 7, x - 6:x + 7] -= 10 * np.exp(-(np.mgrid[-6:7, -6:7] ** 2).sum(0) / 8)
    assert blank_sky(junk, m.inner).width == pytest.approx(truth, rel=0.01)
    src = make_noise_mock(n=1024, bad_fraction=0.0)
    with_sources = blank_sky(src.smoothed(src.native()), src.inner)
    assert 0.03 < 1 - with_sources.mask.sum() / src.inner.sum() < 0.3
    assert 1.0 < with_sources.width / truth < 1.06                  # faint sources below the clip: a few percent


def test_bad_pixel_cut_finds_the_bad_native_pixels_only():
    m = make_noise_mock(n=1024, bad_fraction=0.003)
    sci, wht = m.native(), np.ones(m.noise.shape, np.float32)
    flagged = sci * np.sqrt(wht) < bad_pixel_cut(sci, wht)
    bad = m.bad < 0
    assert not flagged[~bad].any() and flagged[bad].mean() > 0.9     # missed: -5 to -6 sigma, or on a source
    assert flagged[m.bad < -10].mean() > 0.99


def test_bands_remove_bad_pixels_in_every_read_and_window():
    m = make_noise_mock(n=512, bad_fraction=0.003)
    regions = np.zeros((512, 512), np.int64)
    regions[:, 256:] = 1
    bands = Bands.from_arrays({"f444w": m.native()}, whts={"f444w": np.ones((512, 512), np.float32)},
                              regions={"f444w": regions}).remove_bad_pixels()
    flagged = np.zeros(512 * 512, bool)
    flagged[bands.bad["f444w"]] = True
    flagged = flagged.reshape(512, 512)
    assert flagged[m.bad < -10].mean() > 0.99 and not flagged[m.bad == 0].any()   # missed: on a bright source
    assert np.all(bands.read_band(0)[1][flagged] == 0) and np.all(bands.read_band(0)[1][~flagged] == 1)
    win = bands.window(100, 300, 200, 400)
    assert np.array_equal(win.read_band(0)[1] == 0, flagged[100:300, 200:400])
    assert np.array_equal(win.region_window(0), regions[100:300, 200:400])
    again = bands.remove_bad_pixels()                                       # removing twice keeps the same set
    assert np.array_equal(again.bad["f444w"], bands.bad["f444w"])


def test_holes_in_the_footprint_are_no_edge():
    foot = np.zeros((300, 300), bool)
    foot[10:-10, 10:-10] = True
    foot[30:270:17, 30:270:23] = False                                      # isolated pixels without weight
    inner = footprint_inner(foot, 20)
    expect = np.zeros_like(foot)
    expect[30:-30, 30:-30] = True                                           # only the outer border is lost
    assert np.array_equal(inner, expect & foot)


def test_matched_snr_has_unit_width_next_to_pixels_without_data():
    rng = np.random.default_rng(2)
    wht = np.full((600, 600), 4.0, np.float32)
    wht[rng.random(wht.shape) < 0.05] = 0.0                          # 5% of the pixels without data
    sci = (rng.normal(size=wht.shape) / 2.0).astype(np.float32)
    k = np.outer(*[np.exp(-np.arange(-7, 8) ** 2 / (2 * 1.7 ** 2))] * 2)
    z = matched_snr(sci, wht, k / k.sum())[20:-20, 20:-20]
    assert lower_half_sigma(z)[1] == pytest.approx(1.0, rel=0.02)


def mock_bands(n: int = 512, bad_fraction: float = 0.003, wht_scale=(1.0, 1e6)) -> tuple[Bands, list]:
    """Two bands of the noise mock, drizzle-like: 1 / sqrt(wht) is the large-scale noise, the pixel noise 0.53 of it;
    the weights of the second band are off by a factor 1e6 (the science is not)."""
    from scipy import ndimage

    w = np.random.default_rng(99).normal(size=(1024, 1024)).astype(np.float32)
    r = float(ndimage.gaussian_filter(w, 0.57).std() / w.std())          # pixel noise / large-scale noise
    names = ("f356w", "f444w")
    mocks = [make_noise_mock(n=n, bad_fraction=bad_fraction, seed=s) for s in (11, 12)]
    scis = {b: mk.native() for b, mk in zip(names, mocks)}
    whts = {b: np.full((n, n), r ** 2 * c, np.float32) for b, c in zip(names, wht_scale)}
    return Bands.from_arrays(scis, whts=whts), mocks


def test_region_noise_is_scale_free_and_removes_bad_pixels_from_every_build():
    raw, mocks = mock_bands()
    bands = raw.remove_bad_pixels()
    bank = default_bank(bands.names)
    cfg = DetectConfig(noise="overlap_regions", region_min_pixels=2000)
    det = DetectionImage.build(bands, bank, cfg)
    for nf, c in zip(det.noise, (1.0, 1e6)):           # factor x 1/sqrt(wht) = the noise at the kernel scale
        assert nf.factors[0] / np.sqrt(c) == pytest.approx(1.0, abs=0.06)    # faint sources: a few percent
    inner = (slice(30, -30),) * 2
    _, wg = lower_half_sigma(det.g[inner])
    assert 0.95 < wg < 1.15
    neg = DetectionImage.build(bands, bank, cfg, negate=True, like=det)
    bad = (mocks[0].bad < 0) | (mocks[1].bad < 0)
    assert np.all(neg.g[bad] < 8.0)          # bad pixels have no weight in the negated build: no false peaks there
    plain = DetectionImage.build(raw, bank, DetectConfig(noise="weight"))
    plain_neg = DetectionImage.build(raw, bank, DetectConfig(noise="weight"), negate=True, like=plain)
    assert plain_neg.g[mocks[0].bad < 0].max() > 8.0     # without the cut they are strong false peaks

"""The chi-mean detection image, smoothed first: positive (default) and sign-blind."""
import numpy as np
import pytest

from onecat import Bands, ChiMeanImage, DetectConfig, chi_mean, chi_moments, gaussian_kernel, segment, smoothed_snr

from conftest import BANDS, gaussian_source, mock_bands

FOUR = BANDS[-4:]


def test_chi_moments():
    assert chi_moments(1, True) == pytest.approx((1 / np.sqrt(2 * np.pi), 0.5))
    assert chi_moments(3, False)[1] == 3.0
    rng = np.random.default_rng(0)
    z = np.maximum(rng.normal(size=(200000, 5)), 0)
    assert chi_moments(5, True)[0] == pytest.approx(np.sqrt((z ** 2).sum(axis=1)).mean(), abs=0.01)


@pytest.mark.parametrize("positive", [True, False])
def test_unit_scatter_on_noise_for_any_number_of_bands(positive):
    rng = np.random.default_rng(1)
    bands, _ = mock_bands(rng, shape=(300, 400), bands=FOUR, rms=[1.0, 2.0, 0.5, 3.0])
    whts = {b: bands.read_band(i)[1] for i, b in enumerate(FOUR)}
    whts[FOUR[0]][:, 200:] = 0.0                                    # the first band covers the left half only
    half = Bands.from_arrays({b: bands.read_band(i)[0] for i, b in enumerate(FOUR)}, whts=whts)
    img = ChiMeanImage.build(half, positive=positive)
    assert img.sigmas == pytest.approx(np.full(4, np.sqrt((gaussian_kernel(img.kernel_fwhm).astype(float) ** 2).sum())), rel=0.05)
    for part in (img.image[20:-20, 20:180], img.image[20:-20, 220:-20]):          # 4 bands, 3 bands
        assert abs(part.mean()) < 0.12 and part.std() == pytest.approx(1.0, abs=0.1)    # s_b is known to a few percent


def test_positive_image_ignores_a_negative_source():
    rng = np.random.default_rng(2)
    src = [(100.0, 100.0, [60.0] * 4), (200.0, 200.0, [-60.0] * 4)]
    bands, _ = mock_bands(rng, shape=(300, 300), bands=FOUR, sources=src)
    pos = ChiMeanImage.build(bands)
    blind = ChiMeanImage.build(bands, positive=False)
    assert pos.image[100, 100] > 8 and blind.image[100, 100] > 8
    assert pos.image[200, 200] < 0 and blind.image[200, 200] > 8
    o = segment(pos.image, 4.0).objects                        # C has a chi-like upper tail: noise peaks pass 4.0
    assert np.hypot(o["x"] - 100, o["y"] - 100).min() < 1 and np.hypot(o["x"] - 200, o["y"] - 200).min() > 10
    neg = ChiMeanImage.build(bands, negate=True, like=pos)
    assert neg.image[200, 200] > 8 and neg.image[100, 100] < 0


def test_window_equals_the_full_image_away_from_its_edge():
    rng = np.random.default_rng(3)
    bands, _ = mock_bands(rng, shape=(300, 300), bands=FOUR, sources=[(150.0, 140.0, [30.0, 20.0, 10.0, 5.0])])
    img = ChiMeanImage.build(bands, DetectConfig(strip_rows=64))           # strips: same image as one block
    one = ChiMeanImage.build(bands, like=img)
    assert np.array_equal(img.image, one.image)
    scis, whts = bands.read_window(60, 240, 50, 230)
    win = img.window(scis, whts)
    m = gaussian_kernel(img.kernel_fwhm).shape[0] // 2
    assert np.allclose(win[m:-m, m:-m], img.image[60 + m:240 - m, 50 + m:230 - m], atol=1e-5)


def test_smoothed_snr_is_linear_so_a_source_adds_its_own_term():
    rng = np.random.default_rng(4)
    bands, _ = mock_bands(rng, shape=(120, 120), bands=FOUR, rms=[1.0, 2.0, 0.5, 3.0])
    scis, whts = bands.read_window(0, 120, 0, 120)
    img = ChiMeanImage.build(bands)
    rmss, kernel = img.rms(whts), gaussian_kernel(img.kernel_fwhm)
    src = [f * gaussian_source((120, 120), 61.3, 58.6) for f in (40.0, 30.0, 20.0, 10.0)]
    both = smoothed_snr([s + p for s, p in zip(scis, src)], rmss, kernel)
    parts = [a + b for a, b in zip(smoothed_snr(scis, rmss, kernel), smoothed_snr(src, rmss, kernel))]
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(both, parts))
    z = [(a + b) / s for a, b, s in zip(smoothed_snr(scis, rmss, kernel), smoothed_snr(src, rmss, kernel), img.sigmas)]
    assert np.allclose(chi_mean(z)[0], img.window([s + p for s, p in zip(scis, src)], whts), atol=1e-4)


def test_write_and_read(tmp_path):
    rng = np.random.default_rng(5)
    bands, _ = mock_bands(rng, shape=(120, 120), bands=FOUR)
    img = ChiMeanImage.build(bands, DetectConfig(thresh_sigma=3.3))
    img.write(tmp_path / "chi.fits")
    back = ChiMeanImage.read(tmp_path / "chi.fits")
    assert np.array_equal(back.image, img.image) and back.bands == img.bands and back.thresh == 3.3
    assert back.sigmas == pytest.approx(img.sigmas) and back.positive and back.kernel_fwhm == img.kernel_fwhm
    scis, whts = bands.read_window(0, 120, 0, 120)
    assert np.array_equal(back.window(scis, whts), img.window(scis, whts))


def test_separable_smoothing_equals_the_two_dimensional_convolution():
    from onecat.significance import separable_factor, smooth

    rng = np.random.default_rng(6)
    a = rng.normal(size=(150, 170)).astype(np.float32)
    a[:20, :30] = -np.inf                                               # no data
    k = gaussian_kernel(3.5)
    fast, ref = smooth(a, k, separable=True), smooth(a, k)
    assert separable_factor(k) is not None and np.array_equal(np.isfinite(fast), np.isfinite(ref))
    assert np.allclose(fast[np.isfinite(ref)], ref[np.isfinite(ref)], atol=1e-6)
    box = np.ones((5, 5), np.float32) / 25
    box[0, 0] = 0.0                                                     # does not factor: the 2-D convolution is used
    assert separable_factor(box) is None and np.array_equal(smooth(a, box, separable=True), smooth(a, box))

"""V1: noise factors per weight region; rescaled rms; clipped white noise."""
import numpy as np
import pytest

from onecat import aperpy_factors, region_noise_factors, region_rms, rescaled_rms, white_noise
from onecat.noise import nearest_measured


def three_region_mock(seed: int = 1):
    rng = np.random.default_rng(seed)
    w = np.ones((600, 600), np.float32)
    w[:, 200:400] = 4.0
    w[:, 400:] = 16.0
    w *= rng.uniform(0.9, 1.1, w.shape).astype(np.float32)
    true = np.where(w < 2, 1.3, np.where(w < 8, 1.5, 1.2))
    sci = (rng.normal(0, 1, w.shape) * true / np.sqrt(w)).astype(np.float32)
    for _ in range(300):                                   # positive sources: the negative half stays noise
        y, x = rng.integers(5, 595, 2)
        sci[y - 2:y + 3, x - 2:x + 3] += rng.uniform(0.5, 20)
    return sci, w


def test_factors_recover_the_true_pixel_noise_per_weight_class():
    sci, w = three_region_mock()
    nf = aperpy_factors(sci, w, 3)
    assert len(nf.factors) == 3
    assert nf.factors[0] == pytest.approx(1.3, rel=0.015)
    assert np.allclose(nf.factors[1:], [1.5, 1.2], rtol=0.035)     # mean free: 1.5-2.8% high, as aperpy


def test_aperpy_factors_equal_aperpys_own():
    """aperpy (max_matched.noise_region_factors, same mock): factors 1.29836, 1.52211, 1.23325; its fit fixes the
    Gaussian mean at zero in the lowest-weight class and leaves it free in the others, and so does aperpy_factors."""
    sci, w = three_region_mock()
    nf = aperpy_factors(sci, w, 3)
    assert np.allclose(nf.factors, [1.29836, 1.52211, 1.23325], rtol=2e-3)


def test_rescaled_rms_is_inf_without_data():
    sci, w = three_region_mock()
    w[:10] = 0.0
    nf = aperpy_factors(sci, w, 3)
    r = rescaled_rms(w, nf)
    assert r.dtype == np.float32 and np.all(np.isinf(r[:10])) and np.all(np.isfinite(r[10:]))
    z = sci[10:] / r[10:]
    assert 1.4826 * np.median(np.abs(z - np.median(z))) == pytest.approx(1.0, abs=0.05)   # robust: sources are 2% of pixels


def test_white_noise_is_zero_where_the_rms_is_far_above_the_median():
    r = np.full((200, 200), 2.0, np.float32)
    r[0, :5] = 1e4
    r[1, 0] = np.inf
    out = white_noise(np.random.default_rng(0), [r], clip=5.0)[0]
    assert np.all(out[0, :5] == 0) and out[1, 0] == 0
    assert np.std(out[2:]) == pytest.approx(2.0, rel=0.02)


def test_white_noise_draws_do_not_depend_on_the_clip():
    r = np.full((50, 50), 2.0, np.float32)
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    white_noise(a, [r, r], clip=5.0)
    white_noise(b, [r, r], clip=np.inf)
    assert a.integers(0, 2**31) == b.integers(0, 2**31)


def exposure_region_mock(seed: int = 2, n: int = 512):
    """Four exposure regions of the same weight whose noise differs by a factor (the UDS F250M case: the noise
    follows the exposure set, not the weight), plus a 30 x 30 px region too small to measure."""
    rng = np.random.default_rng(seed)
    wht = np.full((n, n), 4.0, np.float32)
    regions = np.zeros((n, n), np.int64)
    regions[n // 2:, :] = 1
    regions[:, n // 2:] += 2
    regions[10:40, 10:40] = 4
    true = np.array([1.0, 1.3, 1.1, 0.9, 2.0])
    sci = (rng.normal(size=(n, n)) * true[regions] / np.sqrt(wht)).astype(np.float32)
    return sci, wht, regions, true


def test_region_factors_recover_the_noise_of_each_exposure_region():
    sci, wht, regions, true = exposure_region_mock()
    rn = region_noise_factors(sci, wht, regions, min_pixels=20000, edge=0)
    assert rn.measured.tolist() == [True, True, True, True, False]
    assert np.allclose(rn.factors[:4], true[:4], rtol=0.03)
    assert rn.factors[4] == rn.factors[0]                         # too small: the factor of its nearest region


def test_region_factors_at_a_kernel_scale_include_the_pixel_correlations():
    """Noise correlated by a 3 x 3 box: at the scale of a Gaussian kernel the factor is the correlation factor
    kappa > 1 (white noise with a correct weight map gives 1 at any kernel)."""
    from scipy.ndimage import uniform_filter

    rng = np.random.default_rng(4)
    z = uniform_filter(rng.normal(size=(600, 600)), 3) * 3.0     # unit pixel variance, correlated over 3 px
    wht = np.ones_like(z)
    regions = np.zeros(z.shape, np.int64)
    g = np.exp(-0.5 * (np.arange(-6, 7) / 1.5) ** 2)
    kern = np.outer(g, g)
    white = region_noise_factors(rng.normal(size=z.shape), wht, regions, kernel=kern, min_pixels=1000).factors[0]
    corr = region_noise_factors(z, wht, regions, kernel=kern, min_pixels=1000).factors[0]
    assert white == pytest.approx(1.0, abs=0.03)
    assert corr > 1.5


def test_region_offsets_measure_the_background_of_each_region(caplog):
    """A pedestal of 0.3 sigma in one region: its offset reads 0.3, the others 0, and the step warns."""
    sci, wht, regions, true = exposure_region_mock()
    sci = sci + np.where(regions == 2, 0.3 * true[2] / 2.0, 0.0).astype(np.float32)   # sigma of region 2 is 1.1 / 2
    with caplog.at_level("WARNING", logger="onecat.noise"):
        rn = region_noise_factors(sci, wht, regions, min_pixels=20000, edge=0)
    assert rn.offsets[2] == pytest.approx(0.3, abs=0.02)
    assert np.allclose(rn.offsets[[0, 1, 3]], 0.0, atol=0.02)
    assert np.isnan(rn.offsets[4])                                  # too small: not measured
    assert "background steps between exposure regions" in caplog.text and "2: 0.3" in caplog.text


def test_nearest_measured_gives_a_small_region_the_region_it_mostly_borders():
    regions = np.full((60, 100), -1, np.int64)
    regions[:, :45] = 0
    regions[:, 52:] = 1
    regions[:, 45:48] = 2                                          # a sliver next to region 0, 5 px from region 1
    regions[:5, 60:70] = 3                                         # an island in region 1
    near = nearest_measured(regions, np.array([True, True, False, False, False]))
    assert near.tolist() == [0, 1, 0, 1, -1]                       # region 4 has no pixels


def test_a_region_too_small_for_its_level_takes_the_sky_of_its_nearest_region():
    """A pedestal of 0.3 sigma on region 0 and on the 30 x 30 px region 4 inside it: every measured region's sky is its
    own level, and region 4, with too few pixels for its own, takes the sky of region 0."""
    sci, wht, regions, true = exposure_region_mock()
    sci = sci + np.where(np.isin(regions, [0, 4]), 0.3 * true[0] / 2.0, 0.0).astype(np.float32)
    rn = region_noise_factors(sci, wht, regions, min_pixels=20000, edge=0)
    assert not rn.measured[4] and rn.neighbor.tolist() == [0, 1, 2, 3, 0]
    sky = rn.sky()
    assert sky[4] == sky[0]
    assert sky[0] == pytest.approx(0.15, abs=0.01)                 # science units: 0.3 sigma of region 0
    assert np.allclose(sky[1:4], 0.0, atol=0.01)


def test_region_rms_applies_the_factor_of_each_pixel():
    sci, wht, regions, _ = exposure_region_mock()
    rn = region_noise_factors(sci, wht, regions, min_pixels=20000, edge=0)
    rms = region_rms(wht, regions, rn)
    assert rms[300, 100] == pytest.approx(rn.factors[1] / 2.0)
    assert rms[20, 20] == pytest.approx(rn.factors[0] / 2.0)     # region 4: the factor of region 0 around it
    wht0 = wht.copy()
    wht0[0, 0] = 0
    assert np.isinf(region_rms(wht0, regions, rn)[0, 0])


@pytest.mark.parametrize("n_labels", [1, 30, 70000])
def test_group_order_matches_lexsort(n_labels: int) -> None:
    """Same sorted labels and values as np.lexsort, for 16-bit labels (radix sort) and wider ones."""
    from onecat.noise import group_order

    rng = np.random.default_rng(1)
    lab = rng.integers(0, n_labels, 200_000).astype(np.int32)
    v = rng.normal(size=lab.size).astype(np.float32)
    ref = np.lexsort((v, lab))
    o = group_order(lab, v)
    np.testing.assert_array_equal(lab[o], lab[ref])
    np.testing.assert_array_equal(v[o], v[ref])
    np.testing.assert_array_equal(lab[group_order(lab)], np.sort(lab))
    assert len(group_order(lab[:0], v[:0])) == 0


def test_group_runs_and_order_statistics() -> None:
    """group_runs = np.unique on sorted labels; _lower_half_order = the picks from the sorted values."""
    from onecat.noise import LOWER, _lower_half_order, group_runs

    rng = np.random.default_rng(2)
    lab = np.sort(rng.integers(0, 50, 100_000))
    ids, start, n = group_runs(lab)
    ref = np.unique(lab, return_index=True, return_counts=True)
    for a, b in zip((ids, start, n), ref, strict=True):
        np.testing.assert_array_equal(a, b)
    assert all(len(a) == 0 for a in group_runs(lab[:0]))
    for size in (101, 5000, 5001):
        x = rng.normal(size=size).astype(np.float32)
        xs = np.sort(x)
        med = float(xs[size // 2])
        assert _lower_half_order(x) == (med, med - float(xs[int(LOWER * size)]))


def test_strip_versions_equal_the_whole_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """footprint_inner, matched_snr and matched_flux in strips of 37 rows give the result on the whole image."""
    from scipy import ndimage

    from onecat import noise
    from onecat.noise import footprint_inner, matched_flux, matched_snr

    rng = np.random.default_rng(3)
    n = 200
    foot = np.zeros((n, n), bool)
    foot[20:180, 10:190] = True
    foot[rng.integers(0, n, 300), rng.integers(0, n, 300)] = False          # holes inside, outside unchanged
    sci = rng.normal(size=(n, n)).astype(np.float32)
    wht = np.where(foot, rng.uniform(0.5, 2.0, (n, n)), 0.0).astype(np.float32)
    k = np.outer(*(2 * [np.exp(-0.5 * (np.arange(-7, 8) / 1.7) ** 2)]))
    whole = ndimage.distance_transform_edt(ndimage.binary_fill_holes(foot)) > 20
    monkeypatch.setattr(noise, "STRIP_ROWS", 37)
    np.testing.assert_array_equal(footprint_inner(foot, 20), foot & whole)
    assert footprint_inner(np.ones((n, n), bool), 20).all()                 # no pixel outside: all inner
    strips = matched_snr(sci, wht, k), matched_flux(sci, wht, k)
    monkeypatch.setattr(noise, "STRIP_ROWS", 10_000)
    np.testing.assert_array_equal(strips[0], matched_snr(sci, wht, k))
    np.testing.assert_array_equal(strips[1], matched_flux(sci, wht, k))


def test_blank_sky_dilation_in_strips(monkeypatch: pytest.MonkeyPatch) -> None:
    """blank_sky grows its clips in strips (with threads): the same mask as on the whole image."""
    from onecat import noise
    from onecat.noise import blank_sky

    rng = np.random.default_rng(4)
    img = rng.normal(size=(300, 120)).astype(np.float32)
    img[rng.integers(0, 300, 40), rng.integers(0, 120, 40)] += 8.0           # sources to clip and grow
    valid = np.ones(img.shape, bool)
    monkeypatch.setattr(noise, "STRIP_ROWS", 23)
    monkeypatch.setenv("ONECAT_THREADS", "4")
    monkeypatch.setattr(noise, "threads_for", lambda shape: None)           # threads even on this small image
    a = blank_sky(img, valid)
    monkeypatch.setattr(noise, "STRIP_ROWS", 10_000)
    b = blank_sky(img, valid)
    np.testing.assert_array_equal(a.mask, b.mask)
    assert (a.median, a.width, a.n_pass) == (b.median, b.width, b.n_pass)

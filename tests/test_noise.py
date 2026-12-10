"""V1: noise factors per weight region; rescaled rms; clipped white noise."""
import numpy as np
import pytest

from onecat import noise_factors, rescaled_rms, white_noise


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


def test_factors_recover_the_true_pixel_noise_per_region():
    sci, w = three_region_mock()
    nf = noise_factors(sci, w, 3)
    assert len(nf.factors) == 3
    assert np.allclose(nf.factors, [1.3, 1.5, 1.2], rtol=0.015)


def test_first_region_equals_aperpy():
    """aperpy (max_matched.noise_region_factors, same mock): factors 1.29836, 1.52211, 1.23325. Its fit leaves the
    Gaussian mean free in regions 2 and 3, which biases them high by 1.5-2.8% against the truth (1.5, 1.2); onecat
    fixes the mean at zero everywhere, so only region 1 is identical."""
    sci, w = three_region_mock()
    nf = noise_factors(sci, w, 3)
    assert nf.factors[0] == pytest.approx(1.29836, rel=1e-4)
    assert np.allclose(nf.factors[1:], [1.52211, 1.23325], rtol=0.03)


def test_rescaled_rms_is_inf_without_data():
    sci, w = three_region_mock()
    w[:10] = 0.0
    nf = noise_factors(sci, w, 3)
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

"""V2: unit-normal significance on pure noise; gaussianize and its inverse."""
import numpy as np
import pytest

from onecat import STACK, DetectionImage, default_bank, gaussianize, snr_from_significance

from conftest import BANDS, mock_bands


def test_gaussianize_is_monotonic_and_finite_in_the_tail():
    s = np.array([-3.0, 0.0, 2.0, 5.0, 12.0, 30.0, 37.0, 39.0, 50.0, 300.0, 1e4])
    g = gaussianize(s, 20.0)
    assert np.all(np.isfinite(g)) and np.all(np.diff(g) > 0)
    assert abs(g[-1] - 1e4) < 1.0
    assert gaussianize(np.array([1.0]), 1.0)[0] == pytest.approx(1.0)


def test_gaussianize_keeps_the_sign_in_the_lower_tail():
    # S_max < ~-10 underflows Phi(S)^K_eff; the upper-tail asymptote there turned a bright negative source (negated
    # data, negative artifacts) into a bright positive detection (v18: 1410 bright max-matched negated detections).
    s = np.array([-1e4, -300.0, -50.0, -20.0, -11.0, -10.0, -9.0, -3.0, 0.0, 3.0, 9.0, 20.0, 50.0])
    for k in (1.0, 14.6, 25.0):
        g = gaussianize(s, k)
        assert np.all(np.isfinite(g)) and np.all(np.diff(g) > 0)
        assert np.all(g[s < 0] < 0)


def test_snr_from_significance_keeps_the_sign_in_the_lower_tail():
    g = np.array([-1e4, -300.0, -130.0, -50.0, -5.0, 0.0, 5.0, 50.0])
    s = snr_from_significance(g, 14.6)
    assert np.all(np.isfinite(s)) and np.all(np.diff(s) > 0) and np.all(s[g < 0] < 0)


def test_snr_from_significance_inverts_gaussianize():
    s = np.array([-2.0, 0.0, 1.0, 3.0, 5.0, 8.0, 20.0, 35.0, 60.0, 500.0])
    for k in (1.0, 5.0, 25.0):
        assert np.allclose(snr_from_significance(gaussianize(s, k), k), s, rtol=1e-5, atol=1e-4)


def test_pure_noise_gives_a_unit_normal_significance():
    rng = np.random.default_rng(1)
    bands, _ = mock_bands(rng, (500, 500), rms=rng.uniform(0.5, 2.0, len(BANDS)))
    bank = default_bank(BANDS)
    det = DetectionImage.build(bands, bank, STACK)
    g = det.g
    assert g.dtype == np.float32 and det.kmax.min() >= 0
    # K_eff is calibrated at the median of the maximum, so G is unit-normal at the median and in the upper tail
    # (what the threshold uses) to a few percent; its width over the bulk is 1.07 here.
    assert abs(np.median(g)) < 0.05 and abs(np.std(g) - 1) < 0.1
    assert 0.0005 < np.mean(g > 3.0) < 0.003                       # unit normal: 0.00135
    assert 1.0 < det.k_eff < len(bank) and det.thresh_flag > det.thresh_sigma

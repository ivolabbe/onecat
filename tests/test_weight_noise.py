"""Noise from the weight maps: sigma_k and K_eff must not depend on faint sources in the data.

Faint galaxies below the limit add the same signal to every band, so a broad template (flat f_nu) gains a positive
tail that a sigma-clipped standard deviation counts as noise. On MINERVA-UDS this inflated sigma_flat by x1.4 against
the single-band templates, and max-matched lost 0.37 mag on continuum sources (v15, 2026-12-11). onecat now takes the
noise from the weight maps (user decision 2026-12-11)."""
import numpy as np
import pytest

import onecat as oc
from onecat.significance import effective_templates_weights, kernel_norm

from conftest import BANDS, mock_bands


def test_k_eff_from_weights_matches_independent_and_identical_templates():
    """K identical templates: K_eff = 1; K orthogonal ones (identity bank, equal depths): K_eff = K."""
    ivar = np.ones((500, 6))
    assert effective_templates_weights(np.ones((4, 6)), ivar) == pytest.approx(1.0, abs=0.05)
    assert effective_templates_weights(np.eye(6), ivar) == pytest.approx(6.0, rel=0.1)


def test_sigma_k_is_the_kernel_norm_and_white_noise_is_unit_normal():
    rng = np.random.default_rng(4)
    bands, _ = mock_bands(rng, (300, 300))
    det = oc.DetectionImage.build(bands, oc.default_bank(list(BANDS)), oc.DetectConfig())
    np.testing.assert_allclose(det.sigmas, kernel_norm(oc.gaussian_kernel(3.5)))
    from onecat.significance import snr_from_significance
    s = snr_from_significance(det.g[20:-20, 20:-20], det.k_eff)
    assert np.median(s) > 0 and np.percentile(det.g[20:-20, 20:-20], 50) == pytest.approx(0.0, abs=0.1)


def test_flat_template_noise_is_unchanged_by_faint_galaxies():
    """Same noise, with and without 1500 faint flat sources (below 1 sigma per band): sigma_flat and K_eff agree."""
    sig, keff = [], []
    for nsrc in (0, 1500):
        rng = np.random.default_rng(11)
        src = [(x, y, [f] * len(BANDS)) for x, y, f in
               zip(rng.uniform(0, 400, nsrc), rng.uniform(0, 400, nsrc), rng.exponential(4.0, nsrc))]
        bands, _ = mock_bands(rng, (400, 400), sources=src)
        det = oc.DetectionImage.build(bands, oc.default_bank(list(BANDS)), oc.DetectConfig())
        sig.append(det.sigmas[det.names.index("flat")])
        keff.append(det.k_eff)
    assert sig[1] == pytest.approx(sig[0], rel=0.03)
    assert keff[1] == pytest.approx(keff[0], rel=0.03)

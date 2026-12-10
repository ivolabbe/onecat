"""The total-magnitude image: the flux stack recovers a flat-f_nu source's total flux."""
import numpy as np
import pytest

from onecat import DetectionImage, default_bank, nircam_1_5um_weights, total_image

from conftest import BANDS, mock_bands


def test_flux_stack_recovers_the_total_flux():
    rng = np.random.default_rng(15)
    bands, _ = mock_bands(rng, (120, 120), rms=[0.2] * len(BANDS), sources=[(60, 60, [100.0] * len(BANDS))])
    det = DetectionImage.build(bands, default_bank(BANDS))
    flux, err = total_image(bands, det)
    assert flux[40:81, 40:81].sum() == pytest.approx(100.0, rel=0.02)
    n = nircam_1_5um_weights(list(BANDS)).sum()
    assert np.nanmedian(err) == pytest.approx(0.2 * det.noise[0].factors[0] / np.sqrt(n), rel=0.05)

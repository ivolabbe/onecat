"""V8: rendering, positions and completeness against the matched-filter prediction."""
import numpy as np
import pytest
from scipy.signal import fftconvolve

from onecat import (
    Bands,
    DetectionImage,
    InjectConfig,
    Template,
    completeness,
    empty_positions,
    gaussian_kernel,
    logistic_fit,
    render_source,
    segment,
)

from conftest import gaussian_source


def psf_stamp(sigma=1.7, half=12):
    return gaussian_source((2 * half + 1, 2 * half + 1), half, half, sigma)


@pytest.mark.parametrize("re_pix", [0.0, 1.75])
def test_render_source_has_unit_total(re_pix):
    img = render_source(psf_stamp(), (101, 101), 50.3, 49.6, re_pix)
    assert img.sum() == pytest.approx(1.0, abs=2e-3)
    yy, xx = np.mgrid[:101, :101]
    assert (img * xx).sum() / img.sum() == pytest.approx(50.3, abs=0.02)
    assert (img * yy).sum() / img.sum() == pytest.approx(49.6, abs=0.02)


def test_empty_positions_avoid_segments_and_edges():
    seg = np.zeros((200, 200), np.int32)
    seg[90:110, 90:110] = 1
    pos = empty_positions(np.random.default_rng(0), seg, np.ones_like(seg, bool), 50, margin=20, min_dist=4)
    x, y = pos[:, 0], pos[:, 1]
    assert np.all((x >= 20) & (x < 180) & (y >= 20) & (y < 180))
    assert not np.any((x > 86) & (x < 113) & (y > 86) & (y < 113))


def test_completeness_matches_the_matched_filter_prediction():
    """One band, one template (K_eff = 1, so G = S): 50% where the expected smoothed peak equals the threshold."""
    rng = np.random.default_rng(14)
    shape = (700, 700)
    sci = rng.normal(0, 1, shape).astype(np.float32)
    bands = Bands(["f444w"], [sci], [np.ones(shape, np.float32)])
    bank = [Template("flat", np.ones(1))]
    det = DetectionImage.build(bands, bank)
    assert det.k_eff == pytest.approx(1.0, abs=0.02)
    psf = psf_stamp()
    kern = gaussian_kernel(det.kernel_fwhm)
    peak = fftconvolve(render_source(psf, (41, 41), 20, 20, 0.0), kern, mode="same").max()
    cfg = InjectConfig(re_pix=0.0, zeropoint=0.0)
    m_pred = -2.5 * np.log10(det.thresh_flag * det.sigmas[0] / peak)
    seg = segment(det.g, det.thresh_sigma)
    pos = empty_positions(rng, seg.segmap, np.ones(shape, bool), 120, margin=70)
    mags = m_pred + np.linspace(-1.0, 1.0, 11)
    res = completeness(bands, det, psf, [1.0], mags, pos, cfg)
    m50, _ = logistic_fit(res["mag"], res["detected"])
    assert abs(m50 - m_pred) < 0.05, (m50, m_pred)          # measured: -0.025 mag

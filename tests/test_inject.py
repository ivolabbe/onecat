"""V8: rendering, positions and completeness against the matched-filter prediction."""
import numpy as np
import pytest
from scipy.signal import fftconvolve

from onecat import (
    STACK,
    Bands,
    DetectionImage,
    InjectConfig,
    Template,
    completeness,
    empty_positions,
    gaussian_kernel,
    kernel_norm,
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


@pytest.mark.parametrize("filt", ["exact", "stack"])
def test_completeness_matches_the_matched_filter_prediction(filt):
    """One band, one template (G = S): 50% where the expected smoothed peak equals the threshold."""
    rng = np.random.default_rng(14)
    shape = (700, 700)
    sci = rng.normal(0, 1, shape).astype(np.float32)
    bands = Bands(["f444w"], [sci], [np.ones(shape, np.float32)])
    bank = [Template("flat", np.ones(1))]
    psf = psf_stamp()
    if filt == "stack":
        det = DetectionImage.build(bands, bank, STACK)
        assert det.k_eff == pytest.approx(1.0, abs=0.02)
        kern, rms = gaussian_kernel(det.kernel_fwhm), det.sigmas[0]
    else:
        det = DetectionImage.build(bands, bank)                    # exact filter, region noise, G from its null
        assert det.thresh_flag == pytest.approx(det.thresh_sigma, abs=0.05)
        kern = det.kernels[0]
        rms = det.noise[0].factors[0] * kernel_norm(kern)          # the smoothed noise: kernel-scale factor x |K|
    peak = fftconvolve(render_source(psf, (41, 41), 20, 20, 0.0), kern, mode="same").max()
    cfg = InjectConfig(re_pix=0.0, zeropoint=0.0)
    m_pred = -2.5 * np.log10(det.thresh_flag * rms / peak)
    seg = segment(det.g, det.thresh_sigma)
    pos = empty_positions(rng, seg.segmap, np.ones(shape, bool), 120, margin=70)
    mags = m_pred + np.linspace(-1.0, 1.0, 11)
    res = completeness(bands, det, [psf], [1.0], mags, pos, cfg)
    m50, _ = logistic_fit(res["mag"], res["detected"])
    assert abs(m50 - m_pred) < 0.05, (m50, m_pred)          # measured: stack -0.025 mag


def test_injection_windows_keep_the_exposure_region_maps():
    """Noise per exposure region: the injection windows rebuild G with the region maps of the window."""
    rng = np.random.default_rng(5)
    shape = (320, 320)
    regions = np.zeros(shape, np.int64)
    regions[:, 160:] = 1
    sci = (rng.normal(0, 1, shape) * np.where(regions == 1, 1.3, 1.0)).astype(np.float32)
    bands = Bands(["f444w"], [sci], [np.ones(shape, np.float32)], regions={"f444w": regions})
    det = DetectionImage.build(bands, [Template("flat", np.ones(1))])          # noise "regions" (default)
    assert det.noise[0].region_factors is not None
    pos = np.array([[100.0, 160.0], [220.0, 160.0]])
    res = completeness(bands, det, [psf_stamp()], [1.0], [-6.0, 2.0], pos, InjectConfig(re_pix=0.0, zeropoint=0.0,
                                                                                       window=100))
    assert res["detected"][res["mag"] == -6.0].all() and not res["detected"][res["mag"] == 2.0].any()


def _one_band(sci):
    return Bands(["f444w"], [sci.astype(np.float32)], [np.ones(sci.shape, np.float32)])


def _source(flux, re_pix=2.0, n=1.0):
    from astropy.table import Table
    return Table(rows=[{"flux_f444w": flux, "re_pix": re_pix, "n": n, "q": 1.0, "theta": 0.0}])


def test_induced_detections_none_for_an_isolated_smooth_source():
    """Noiseless: an exponential source gives exactly its own detection and nothing else."""
    from onecat import induced_detections
    shape = (200, 200)
    bands = _one_band(np.zeros(shape))
    det = DetectionImage.build(_one_band(np.random.default_rng(1).normal(0, 1, shape)), [Template("flat", np.ones(1))])
    inj, ind = induced_detections(bands, det, psf_stamp(), _source(200.0), np.array([[100.0, 100.0]]),
                                  InjectConfig(window=120))
    assert bool(inj["own"][0]) and len(ind) == 0


def test_induced_detections_ignore_noise_and_neighbors_already_there():
    """Zero flux adds nothing to a noisy window; a source already in the data is not counted as induced."""
    from onecat import induced_detections
    rng = np.random.default_rng(2)
    shape = (240, 240)
    sci = rng.normal(0, 1, shape)
    sci += 300.0 * render_source(psf_stamp(), shape, 140.0, 120.0, 2.0)          # a neighbor 20 px away
    bands = _one_band(sci)
    det = DetectionImage.build(bands, [Template("flat", np.ones(1))])
    cfg = InjectConfig(window=120)
    inj, ind = induced_detections(bands, det, psf_stamp(), _source(0.0), np.array([[120.0, 120.0]]), cfg)
    assert not bool(inj["own"][0]) and len(ind) == 0
    inj, ind = induced_detections(bands, det, psf_stamp(), _source(200.0), np.array([[120.0, 120.0]]), cfg)
    assert bool(inj["own"][0]) and len(ind) == 0


def test_outskirt_fraction_counts_the_bin_on_valid_pixels_at_the_real_position():
    """Four induced detections in the bin, one of which falls off the image at its source's real position."""
    from astropy.table import Table

    from onecat import outskirt_fraction
    induced = Table({"injection": [0, 0, 1, 1, 1], "dx": [5.0, -5.0, 0.0, 30.0, 3.0], "dy": [0.0, 0.0, 6.0, 0.0, 3.0],
                     "det_snr": [4.0, 4.5, 5.0, 4.0, 20.0]})
    xy = np.array([[50.0, 50.0], [80.0, 50.0]])            # source 1's +30 px detection lands at x = 110, off the image
    f, e = outskirt_fraction(induced, xy, np.ones((100, 100), bool), (3.5, 7.0), n_rep=1, n_bin=10)
    assert f == pytest.approx(0.3) and e == pytest.approx(np.sqrt(3) / 10)

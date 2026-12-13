"""Exact-filter detection maps (onecat.matched) and their use in DetectionImage."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtri, owens_t
from scipy.stats import norm

import onecat as oc
from onecat.chimean import chi2_significance
from onecat.config import DetectConfig
from onecat.detimage import DetectionImage
from onecat.io import read_detection, write_detection
from onecat.matched import (
    band_correlation,
    band_maps,
    correlate,
    invert_term,
    log_bayes_factor,
    null_table,
    template_snr,
    template_term,
)
from onecat.templates import Template


def gauss(fwhm: float, size: int = 21) -> np.ndarray:
    s = fwhm / 2.3548
    y, x = np.mgrid[-(size // 2):size // 2 + 1, -(size // 2):size // 2 + 1]
    p = np.exp(-0.5 * (x * x + y * y) / s ** 2)
    return p / p.sum()


def test_correlate_separable_equals_fft_and_is_a_correlation() -> None:
    rng = np.random.default_rng(0)
    img = rng.standard_normal((64, 64)).astype(np.float32)
    k = gauss(3.0, 11)
    fft = correlate(img, k + 0 * np.eye(11) * 1e-30 + np.where(np.arange(11)[None, :] == 0, 1e-12, 0))   # not separable
    assert np.allclose(correlate(img, k), fft, atol=1e-5)
    delta = np.zeros((32, 32), np.float32)
    delta[16, 16] = 1.0
    shifted = np.zeros((3, 3))
    shifted[1, 2] = 1.0                                         # kernel value at offset (0, +1)
    out = correlate(delta, shifted)
    assert out[16, 15] == pytest.approx(1.0)                    # M_j = sum_i k_i I_(i+j): peak at j = -1


def test_template_snr_unit_variance_and_unbiased_flux() -> None:
    rng = np.random.default_rng(1)
    n = 256
    rms = [np.full((n, n), 1.0, np.float32), np.full((n, n), 0.5, np.float32)]
    rms[1][:, n // 2:] = 1.5                                    # depth step in band 2
    kern = [gauss(2.0), gauss(4.0)]
    vals = []
    for _ in range(6):
        sc = [rng.standard_normal((n, n)).astype(np.float32) * r for r in rms]
        nm, wm, om = band_maps(sc, rms, kern)
        vals.append(template_snr(nm, wm, om, np.array([1.0, 2.0]))[0][20:-20, 20:-20])
    s = np.array(vals)
    assert np.std(s[:, :, :100]) == pytest.approx(1.0, abs=0.03)
    assert np.std(s[:, :, 110:126]) == pytest.approx(1.0, abs=0.05)     # at the step
    src = [np.zeros((n, n), np.float32) for _ in range(2)]
    for b, (f, k) in enumerate(zip((10.0, 20.0), kern)):
        src[b][128 - 10:128 + 11, 64 - 10:64 + 11] = f * k
    nm, wm, om = band_maps(src, rms, kern)
    _, flux, _ = template_snr(nm, wm, om, np.array([1.0, 2.0]))
    assert flux[128, 64] == pytest.approx(10.0, rel=1e-4)       # ML flux of the template's canonical band


def test_null_table_matches_bivariate_union() -> None:
    rho = 0.5
    th = np.arccos(rho)
    a = np.array([[[1.0, 0.0], [np.cos(th), np.sin(th)]]] * 1500)
    tab = null_table(a, "union", np.log([0.5, 0.5]), n_draws=800)
    for s in (3.0, 4.0, 5.0):
        both = norm.sf(s) - 2 * owens_t(s, np.sqrt((1 - rho) / (1 + rho)))
        assert tab.to_sigma(s) == pytest.approx(-ndtri(2 * norm.sf(s) - both), abs=0.015)
    assert tab.from_sigma(float(tab.to_sigma(4.0))) == pytest.approx(4.0, abs=1e-6)


def test_bayes_factor_closed_form_and_inverse() -> None:
    for s, beta in ((0.5, 1.0), (3.0, 0.3), (6.0, 2.0)):
        num = quad(lambda x, s=s, beta=beta: np.exp(-beta * x + s * x - 0.5 * x * x) * beta, 0, np.inf)[0]
        assert log_bayes_factor(np.array(s), np.array(beta)) == pytest.approx(np.log(num), rel=1e-6)
    logw = np.log(np.array([0.7, 0.2, 0.1]))
    beta = np.array([0.5, 1.0, 2.0])
    for comb in ("union", "weighted", "bayes"):
        for lam in (2.0, 10.0, 200.0):
            s = invert_term(lam, comb, logw, beta)
            assert template_term(s, comb, logw, beta) == pytest.approx(np.full(3, lam), rel=1e-6)


def test_band_correlation_recovers_the_input() -> None:
    rng = np.random.default_rng(2)
    n = 400
    r = np.array([[1.0, 0.3], [0.3, 1.0]])
    z = np.einsum("bc,cyx->byx", np.linalg.cholesky(r), rng.standard_normal((2, n, n)))
    rms = [np.ones((n, n), np.float32)] * 2
    nm, wm, om = band_maps(list(z.astype(np.float32)), rms, [gauss(3.0)] * 2)
    assert band_correlation(nm, wm, om)[0, 1] == pytest.approx(0.3, abs=0.03)


def _mock(seed: int = 3, n: int = 192) -> tuple[oc.Bands, list[Template], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    rms = [np.full((n, n), v, np.float32) for v in (1.0, 0.8, 1.2)]
    rms[2][:, : n // 3] = np.inf                                 # band 3 covers two thirds
    sc = [np.where(np.isfinite(r), rng.standard_normal((n, n)) * np.where(np.isfinite(r), r, 0), 0).astype(np.float32)
          for r in rms]
    kern = [gauss(f) for f in (2.0, 3.0, 4.5)]
    for b, k in enumerate(kern):
        sc[b][100 - 10:100 + 11, 120 - 10:120 + 11] += 40.0 * k
    bands = oc.Bands.from_arrays({f"b{i}": s for i, s in enumerate(sc)}, rmss={f"b{i}": r for i, r in enumerate(rms)})
    bank = [Template("flat", np.ones(3), 0.6), Template("red", np.array([0.5, 1.0, 2.0]), 0.3),
            Template("line", np.array([0.0, 1.0, 0.0]), 0.1)]
    return bands, bank, kern


@pytest.mark.parametrize("combine", ["union", "weighted", "bayes"])
def test_exact_build_strips_like_and_io(combine: str, tmp_path) -> None:
    bands, bank, kern = _mock()
    cfg = DetectConfig(filter="exact", combine=combine, null="mc", null_draws=200)
    det = DetectionImage.build(bands, bank, cfg, kernels=kern)
    again = DetectionImage.build(bands, bank, like=det)
    assert np.array_equal(det.g, again.g)
    small = DetectionImage.build(bands, bank, DetectConfig(filter="exact", combine=combine, null="mc", null_draws=200,
                                                           strip_rows=40), kernels=kern)
    assert np.allclose(small.g, det.g, atol=1e-5)
    assert det.kmax[100, 120] >= 0 and det.g[100, 120] > 10 and det.smax[100, 120] > 10
    assert det.bits[100, 120] & 1                                # the flat template alone passes
    neg = DetectionImage.build(bands, bank, negate=True, like=det)
    assert neg.g[100, 120] < 0
    write_detection(det, tmp_path / "g.fits")
    back = read_detection(tmp_path / "g.fits")
    assert back.combine == combine and np.array_equal(back.smax, det.smax)
    assert np.array_equal(DetectionImage.build(bands, bank, like=back).g, det.g)
    cols = oc.detection_columns(oc.segment(det.g, 5.0).segmap, det, 3)
    assert np.all(np.asarray(cols["det_snr"]) > 0)


def test_exact_union_keff_equals_stack_without_psf_differences() -> None:
    """One Gaussian for every band and flat depths: the exact union is the stack filter's S_max, so G agrees."""
    rng = np.random.default_rng(4)
    n = 128
    rms = [np.full((n, n), 1.0, np.float32), np.full((n, n), 0.7, np.float32)]
    sc = [rng.standard_normal((n, n)).astype(np.float32) * r for r in rms]
    bands = oc.Bands.from_arrays({"a": sc[0], "b": sc[1]}, rmss={"a": rms[0], "b": rms[1]})
    bank = [Template("flat", np.ones(2)), Template("b", np.array([0.0, 1.0]))]
    ex = DetectionImage.build(bands, bank, DetectConfig(filter="exact"))
    st = DetectionImage.build(bands, bank, DetectConfig())
    inner = (slice(10, -10), slice(10, -10))
    assert np.allclose(ex.g[inner], st.g[inner], atol=0.03)


def test_chi2_significance_exact_tail() -> None:
    rng = np.random.default_rng(5)
    z = rng.standard_normal((3, 400_000))
    c = chi2_significance((np.maximum(z, 0) ** 2).sum(0), 3)
    assert (c > 3).mean() == pytest.approx(norm.sf(3), rel=0.15)
    assert chi2_significance(np.array([0.0]), 3)[0] == pytest.approx(ndtri(0.5 ** 4), abs=1e-6)


def test_stack_filter_rejects_new_options() -> None:
    bands, bank, _ = _mock()
    with pytest.raises(ValueError):
        DetectionImage.build(bands, bank, DetectConfig(filter="stack", combine="bayes", null="keff"))
    with pytest.raises(ValueError):
        DetectionImage.build(bands, bank, DetectConfig(filter="stack"))            # null='mc' is the exact filter's
    with pytest.raises(ValueError):
        DetectionImage.build(bands, bank, DetectConfig(filter="exact", combine="bayes", null="keff"))


def test_effective_fwhm_and_source_kernels() -> None:
    """A Gaussian kernel is its own closest Gaussian; PSF x exponential source is wider than the PSF."""
    from onecat.matched import effective_fwhm, gaussian_kernels, gaussian_overlap, source_kernels
    fwhm, overlap = effective_fwhm(gaussian_kernels(1, 3.5)[0])
    assert fwhm == pytest.approx(3.5, abs=0.02) and overlap == pytest.approx(1.0, abs=1e-4)
    yy, xx = np.indices((41, 41))
    psf = np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / (2 * 1.5 ** 2))
    point, source = source_kernels([psf], 0.0)[0], source_kernels([psf], 1.75)[0]
    assert point.sum() == pytest.approx(1.0) and source.sum() == pytest.approx(1.0)
    assert effective_fwhm(point)[0] == pytest.approx(1.5 * 2.3548, abs=0.03)
    f_src, o_src = effective_fwhm(source)
    assert f_src > 4.0 and 0.97 < o_src < 1.0 and gaussian_overlap(source, 3.5) < o_src


def test_correlation_factor_of_white_and_correlated_noise() -> None:
    """kappa = 1 for white noise; for noise smoothed with a known kernel c it is |K * c| / |K| (c of unit norm)."""
    from scipy.signal import fftconvolve

    from onecat.matched import gaussian_kernels
    from onecat.noise import correlation_factor, pixel_autocorrelation
    rng = np.random.default_rng(3)
    k = gaussian_kernels(1, 3.5)[0]
    white = rng.standard_normal((900, 900))
    mask = np.ones(white.shape, bool)
    mask[300:340, 200:420] = False                                  # a masked source
    assert correlation_factor(k, pixel_autocorrelation(white, mask)) == pytest.approx(1.0, abs=0.01)
    c = np.outer([0.25, 0.5, 0.25], [0.25, 0.5, 0.25])
    c /= np.sqrt((c ** 2).sum())
    colored = fftconvolve(white, c, mode="same")
    expect = np.sqrt((fftconvolve(k, c) ** 2).sum() / (k ** 2).sum())
    assert expect > 1.5
    assert correlation_factor(k, pixel_autocorrelation(colored, mask)) == pytest.approx(expect, rel=0.01)

"""Smoke tests of the detection study: its scripts compile, its building blocks (noise, chi-means, stacks, significance)
behave on white noise, its inputs (test SEDs, template bank) match onecat's bank rule, and onecat, aperpy's max-matched
branch and the study's own helpers give the same numbers where they share a definition."""
from __future__ import annotations

import importlib
import json
import py_compile

import numpy as np
import pytest

import onecat as oc
from onecat.noise import rescaled_rms, white_noise
from onecat.significance import gaussian_kernel
from onecat.stack import matched_stack

import study_env  # noqa: F401  (study paths on sys.path)
from study_env import APERPY, STUDY, onecat_mocks

needs_aperpy = pytest.mark.skipif(not (APERPY / "max_matched.py").exists(), reason="aperpy max-matched branch missing")


@pytest.fixture(scope="module")
def mi():
    return importlib.import_module("maxmatched_injection")


@pytest.mark.parametrize("path", sorted(p for p in STUDY.rglob("*.py") if "tests" not in p.parts), ids=lambda p: p.name)
def test_study_scripts_compile(path):
    py_compile.compile(str(path), doraise=True)


def test_inputs_follow_the_bank_rule():
    """v15 bank: 17 NIRCam line templates + 4 SEDs, one weight per band of the 24; no HST line templates."""
    bank = json.loads((STUDY / "runs/v15_bank.json").read_text())
    names = bank["names"]
    lines = [n for n in names if n.startswith("line_")]
    assert (len(lines), len(names) - len(lines)) == (17, 4)
    assert not any(n[5:] in oc.templates.HST_BANDS for n in lines)
    assert {len(w) for w in bank["weights"]} == {24}
    seds = json.loads((STUDY / "runs/v14_seds.json").read_text())["seds"]
    assert {"flat_fnu", "lrd_qso1", "quiescent_z3", "continuum_z8", "line_f335m", "two_lines"} <= set(seds)


def test_onecat_bank_rule_drops_hst_lines_and_poor_coverage():
    bands = ["f606w", "f814w", "f090w", "f150w", "f277w", "f335m", "f444w"]
    bank = oc.default_bank(bands)
    assert not any(t.name in ("line_f606w", "line_f814w") for t in bank)
    cov = [1.0, 1.0, 1.0, 1.0, 1.0, 0.05, 1.0]                   # F335M covers 5% of the field
    kept = [t.name for t in oc.covered_bank(bank, cov, 0.1)]
    assert "line_f335m" not in kept and "line_f444w" in kept


def test_study_noise_is_onecat_noise(mi):
    """Same draws, same clip: the study's white noise is onecat's; colored noise without kernels is white noise."""
    rmss = [np.full((64, 64), r, np.float32) for r in (1.0, 2.0, 0.5)]
    rmss[1][:4] = 1e5                                            # weight-map edge: clipped to zero
    a = mi.white_noise(np.random.default_rng(1), rmss)
    b = white_noise(np.random.default_rng(1), rmss)
    c = mi.colored_noise(np.random.default_rng(1), rmss, [None] * 3)
    for x, y, z in zip(a, b, c):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, z)
    assert not a[1][:4].any()


def test_noise_kernel_recovers_the_pixel_correlation(mi):
    """Noise colored with a 3x3 box: the measured kernel reproduces its lag-1 correlation (2/3) and unit variance."""
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(2)
    box = np.ones((3, 3)) / 3.0                                  # unit sum of squares
    z = fftconvolve(rng.normal(size=(1024, 1024)), box, mode="same")
    mask = np.ones(z.shape, bool)
    k, rx, ry = mi.noise_kernel(z, mask, r=4, size=1024)
    assert rx == pytest.approx(2 / 3, abs=0.02) and ry == pytest.approx(2 / 3, abs=0.02)
    w = fftconvolve(rng.normal(size=(512, 512)), k, mode="same")[8:-8, 8:-8]
    assert w.std() == pytest.approx(1.0, abs=0.02)
    assert np.corrcoef(w[:, 1:].ravel(), w[:, :-1].ravel())[0, 1] == pytest.approx(2 / 3, abs=0.03)


@pytest.mark.parametrize("which", ["release", "release_positive", "smoothed", "positive"])
def test_chi_means_are_unit_normal_in_noise(mi, which):
    """All three chi-means are rescaled to zero mean and unit variance in pure noise (21 bands)."""
    rng = np.random.default_rng(3)
    n, shape = 21, (256, 256)
    rmss = [np.ones(shape, np.float32) for _ in range(n)]
    scis = [rng.normal(size=shape).astype(np.float32) for _ in range(n)]
    if which.startswith("release"):
        img = mi.chi_mean(scis, rmss, positive=which == "release_positive")
    else:
        sig = [1.0] * n
        snr = mi.smoothed_snr(scis, rmss, sig)
        sig = [float(np.std(z[20:-20, 20:-20])) for z in snr]    # the study measures this on the data
        img = mi.chi_mean_smoothed(mi.smoothed_snr(scis, rmss, sig), positive=which == "positive")
    core = img[20:-20, 20:-20]
    assert core.mean() == pytest.approx(0.0, abs=0.05)
    assert core.std() == pytest.approx(1.0, abs=0.05)


def test_study_stack_is_onecat_matched_stack(mi):
    rng = np.random.default_rng(4)
    rmss = [np.full((40, 40), r, np.float32) for r in (1.0, 2.0, 3.0)]
    scis = [rng.normal(size=(40, 40)).astype(np.float32) for _ in rmss]
    w = np.array([1.0, 0.5, 0.0])
    np.testing.assert_allclose(mi.linear_stack(scis, rmss, w), matched_stack(scis, rmss, w), rtol=1e-5, atol=1e-6)


def test_single_template_significance(mi):
    """t' of a peak over K_eff templates: t' = t for one template; t'^2 ~ t^2 + 2 ln K_eff (K_eff 3.8 at 5 sigma: 0.05
    mag); the inverse of onecat's Gaussianization."""
    assert float(mi.single_snr(5.0, 1.0)) == pytest.approx(5.0, abs=1e-9)
    t1 = float(mi.single_snr(5.0, 3.8))
    assert t1 == pytest.approx(np.sqrt(25 + 2 * np.log(3.8)), abs=0.05)
    assert 2.5 * np.log10(t1 / 5.0) == pytest.approx(0.05, abs=0.01)
    assert float(oc.gaussianize(np.array([t1]), 3.8)[0]) == pytest.approx(5.0, abs=1e-6)


def test_study_imports_no_aperpy(mi):
    """The study's detection maps come from onecat (mm_onecat), not aperpy's max_matched."""
    import sys
    assert mi.max_matched_arrays.__module__ == "mm_onecat"
    assert "max_matched" not in sys.modules or "aperpy" in str(getattr(sys.modules["max_matched"], "__file__", ""))


@needs_aperpy
def test_onecat_and_aperpy_build_the_same_detection_image():
    """Same bands, bank, sigma_k and K_eff: onecat (via the study's mm_onecat, and DetectionImage.build) and aperpy's
    max_matched_arrays agree to float precision away from the image edge, with the same winning template; the
    measured sigma_k and K_eff agree too."""
    import sys
    m = onecat_mocks()
    mm = importlib.import_module("mm_onecat")
    sys.path.insert(0, str(APERPY))
    ap = importlib.import_module("max_matched")
    rng = np.random.default_rng(5)
    flux = [0, 0, 0, 0, 0, 0, 30, 60, 30, 0, 0]                  # a line-ish source in F335M (+ neighbors)
    bands, _ = m.mock_bands(rng, (200, 200), sources=[(100, 100, flux)])
    bank = oc.default_bank(list(m.BANDS))
    det = oc.DetectionImage.build(bands, bank, oc.DetectConfig())
    scis = [bands.read_band(i)[0] for i in range(len(m.BANDS))]
    rmss = [rescaled_rms(bands.read_band(i)[1], det.noise[i]) for i in range(len(m.BANDS))]
    w = np.array([t.weights for t in bank])
    kern = gaussian_kernel(det.kernel_fwhm)
    g_ap, k_ap, meta_ap = ap.max_matched_arrays(scis, rmss, w, kern, k_eff=det.k_eff, sigmas=det.sigmas)
    g_mm, k_mm, _ = mm.max_matched_arrays(scis, rmss, w, kern, k_eff=det.k_eff, sigmas=det.sigmas)
    core = (slice(20, -20), slice(20, -20))
    for g, k in ((g_ap, k_ap), (g_mm, k_mm)):
        np.testing.assert_allclose(g[core], det.g[core], atol=2e-4)
        assert (k[core] == det.kmax[core]).mean() > 0.999
    assert det.names[int(det.kmax[100, 100])] in ("line_f335m", "line_f277w", "line_f356w")
    s_ap = ap.template_noise(scis, rmss, w, kern)
    s_mm = mm.template_noise(scis, rmss, w, kern)
    np.testing.assert_allclose(s_mm, s_ap, rtol=1e-6)
    _, _, meta_ap = ap.max_matched_arrays(scis, rmss, w, kern, sigmas=s_ap)
    _, _, meta_mm = mm.max_matched_arrays(scis, rmss, w, kern, sigmas=s_mm)
    assert meta_mm["k_eff"] == pytest.approx(meta_ap["k_eff"], rel=1e-6)
    sci, wht = bands.read_band(7)
    th_ap, fa_ap = ap.noise_region_factors(sci, wht, 3)
    th_mm, fa_mm = mm.noise_region_factors(sci, wht, 3)
    np.testing.assert_allclose(fa_mm, fa_ap, rtol=2e-3)


def test_release_loss_golden():
    """Semi-analytic loss of the release chi-mean against the smoothed-first chi-mean: 21 bands, 5 sigma, PSF FWHM 4 px,
    r_e 1.75 px: 0.761 mag (explainer page, 2026-12-11)."""
    rc = importlib.import_module("release_chi")
    assert rc.release_loss()[2] == pytest.approx(0.761, abs=0.005)


def test_acf_noise_factor_matches_colored_noise(mi):
    """rms x corr (v21): the closed-form factor ||K * n|| / ||K|| from the measured autocorrelation equals the measured
    noise of the smoothed image over its white-noise value, for noise colored with a known kernel."""
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(5)
    k = np.array([[0.0, 0.2, 0.0], [0.2, 1.0, 0.35], [0.0, 0.35, 0.1]])
    k /= np.sqrt((k ** 2).sum())                                 # unit pixel variance
    z = fftconvolve(rng.standard_normal((768, 768)), k, mode="same")
    nk, rx, ry = mi.noise_kernel(z, np.ones(z.shape, bool))
    assert rx > 0.3 and ry > 0.3                                 # correlated neighbours
    kern = mi.KERNEL.astype(float)
    truth = mi.acf_noise_factor(kern, k)                         # from the true coloring kernel
    closed = mi.acf_noise_factor(kern, nk)                       # from the measured autocorrelation
    measured = fftconvolve(z, kern, mode="same")[32:-32:3, 32:-32:3].std() / np.sqrt((kern ** 2).sum())
    assert truth > 1.3                                           # far from white
    assert closed == pytest.approx(truth, rel=0.02)
    assert measured == pytest.approx(closed, rel=0.03)
    assert mi.acf_noise_factor(kern, np.ones((1, 1))) == pytest.approx(1.0)      # white pixels: no change

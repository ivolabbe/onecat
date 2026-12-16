"""Smoke tests of the end-to-end run: stacks as banks (smoothed_max), the purity threshold, SEP once, the simple catalog
and its files, and completeness over several stacks on the same injected pixels."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from onecat import (
    CatalogConfig,
    DetectConfig,
    DetectionImage,
    InjectConfig,
    Template,
    completeness,
    default_bank,
    gaussian_kernel,
    identity_bank,
    make_catalog,
    matched_stack,
    negated_snr,
    nircam_1_5um_weights,
    read_detection,
    smoothed_max,
)
from onecat.io import sibling
from onecat.purity import faint_false_fraction
from onecat.significance import smooth

from conftest import BANDS, PSF_SIGMA, gaussian_source, mock_bands

FLAT = [1.0] * len(BANDS)


def test_one_template_bank_is_its_matched_stack_and_identity_bank_the_union():
    rng = np.random.default_rng(1)
    scis = [rng.normal(size=(60, 60)).astype(np.float32) for _ in BANDS]
    rmss = [np.ones((60, 60), np.float32) for _ in BANDS]
    k = gaussian_kernel(3.5)
    w = nircam_1_5um_weights(list(BANDS))
    smax, kmax, _ = smoothed_max(scis, rmss, w[None, :], k, [0.5])
    np.testing.assert_allclose(smax, smooth(matched_stack(scis, rmss, w), k) / 0.5, rtol=1e-6)
    assert (kmax == 0).all()
    ident = np.array([t.weights for t in identity_bank(list(BANDS))])
    umax, ukmax, _ = smoothed_max(scis, rmss, ident, k, [1.0] * len(BANDS))
    single = np.array([smooth(s, k) for s in scis])
    np.testing.assert_allclose(umax, single.max(axis=0), rtol=1e-6)
    np.testing.assert_array_equal(ukmax, single.argmax(axis=0))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A 400 x 400 mock with 40 flat sources from 3 to 30 sigma (aperture S/N); the catalog written to disk."""
    rng = np.random.default_rng(7)
    pos = rng.uniform(30, 370, (40, 2))
    flux = np.geomspace(6, 60, 40)
    bands, _ = mock_bands(rng, (400, 400), sources=[(x, y, [f] * len(BANDS)) for (x, y), f in zip(pos, flux)])
    path = tmp_path_factory.mktemp("cat") / "det.fits"
    res = make_catalog(bands, default_bank(list(BANDS)), path=path)
    return bands, pos, flux, path, res


def test_catalog_threshold_meets_the_purity_target(run):
    bands, _, _, _, res = run
    assert res.det.thresh_sigma > CatalogConfig().scan_sigma
    d, n = negated_snr(bands, res.det)
    assert faint_false_fraction(d, n, res.det.thresh_flag) <= 0.1 + 1e-9


def test_catalog_files_and_columns(run):
    _, _, _, path, res = run
    cat = Table.read(sibling(path, "_cat.fits"))
    seg = fits.getdata(sibling(path, "_segmap.fits"))
    assert len(cat) == seg.max() == len(res.catalog) == len(Table.read(sibling(path, "_objects.fits"))) > 0
    assert {"id", "x", "y", "det_snr", "det_flag", "det_template", "f_f444w", "e_f444w"} <= set(cat.colnames)
    assert read_detection(path).thresh_sigma == pytest.approx(res.det.thresh_sigma)
    assert Table.read(sibling(path, "_purity.ecsv")).meta["max_false"] == 0.1


def test_aperture_flux_of_bright_sources(run):
    """Gaussian PSF (sigma 1.7 px), 8 px aperture: 93.7% of the flux, error sqrt(pi r^2) x rms."""
    _, pos, flux, _, res = run
    cat = res.catalog
    frac = 1 - np.exp(-(4.0 ** 2) / (2 * PSF_SIGMA ** 2))
    for (x, y), f in zip(pos[-5:], flux[-5:]):
        j = int(np.argmin(np.hypot(cat["x"] - x, cat["y"] - y)))
        assert np.hypot(cat["x"][j] - x, cat["y"][j] - y) < 1.0
        assert cat["f_f444w"][j] == pytest.approx(frac * f, abs=4 * cat["e_f444w"][j])
    assert np.nanmedian(cat["e_f444w"]) == pytest.approx(np.sqrt(np.pi * 16), rel=0.05)


def test_completeness_over_several_stacks():
    rng = np.random.default_rng(3)
    bands, _ = mock_bands(rng, (200, 200))
    stacks = {"max_matched": DetectionImage.build(bands, default_bank(list(BANDS)), DetectConfig()),
              "nircam_opt": DetectionImage.build(bands, [Template("nircam_opt", nircam_1_5um_weights(list(BANDS)))],
                                                 DetectConfig())}
    psf = gaussian_source((41, 41), 20, 20)
    pos = np.array([[100.0, 100.0], [60.0, 140.0]])
    res = completeness(bands, stacks, psf, FLAT, [20.0, 31.4], pos, InjectConfig(re_pix=0.0, window=120, zeropoint=31.4))
    assert len(res) == 2 * 2 * 2 and set(res["stack"]) == set(stacks)
    bright = res[res["mag"] == 20.0]
    assert bright["detected"].all()


def test_debug_products(tmp_path):
    """CatalogConfig(debug_products=True) writes the negated G, G's blank sky and per band the S/N, noise factor and
    sky next to G, each on G's grid."""
    from astropy.io import fits

    from onecat import DetectConfig, SegmentConfig, default_bank
    from onecat.pipeline import CatalogConfig, make_catalog

    from conftest import BANDS, mock_bands

    rng = np.random.default_rng(5)
    bands, _ = mock_bands(rng, (128, 140), sources=[(60, 70, [40.0] * len(BANDS))])
    run = make_catalog(bands, default_bank(bands.names), DetectConfig(null_draws=100), SegmentConfig(),
                       CatalogConfig(debug_products=True), path=tmp_path / "g.fits")
    dbg = tmp_path / "g_debug"
    names = {p.name for p in dbg.glob("*.fits")}
    assert {"g_negated.fits", "g_blank_sky.fits"} <= names
    assert {f"{b}_snr.fits" for b in bands.names} | {f"{b}_noise_factor.fits" for b in bands.names} <= names
    neg = fits.getdata(dbg / "g_negated.fits")
    assert neg.shape == run.det.g.shape and not np.array_equal(neg, run.det.g)
    f = fits.getdata(dbg / f"{bands.names[-1]}_noise_factor.fits")
    assert np.isfinite(f).any() and np.nanmedian(f) > 0

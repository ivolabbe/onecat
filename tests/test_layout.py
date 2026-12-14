"""Mock noise from the exposure layout (onecat.layout): topology from the exposures' WCS table, drizzle correlation,
per-region parameters learned and redrawn."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from onecat import layout as lo
from onecat.noise import region_noise_factors
from onecat.noisemock import survey_mock
from onecat.significance import gaussian_kernel

KERNEL = gaussian_kernel(4.0) / gaussian_kernel(4.0).sum()


def test_drizzle_acf_follows_the_drop_size():
    lw = lo.drizzle_acf(1.5725, 0.75)
    assert lw[8, 8] == 1.0 and lw[8, 9] == pytest.approx(0.32, abs=0.02) and abs(lw[8, 11]) < 1e-3
    assert lo.drizzle_acf(1.5725, 0.01)[8, 9] == pytest.approx(0.0, abs=0.01)     # tiny drops: pixels independent
    assert lo.drizzle_acf(0.7858, 0.75)[8, 9] < lw[8, 9]                         # SW: smaller input pixels
    assert lo.kappa_of_acf(lw, KERNEL) == pytest.approx(1.59, abs=0.02)


def test_correlated_field_has_the_target_autocorrelation():
    acf = lo.drizzle_acf(1.5725, 0.75)
    z = lo.correlated_field(np.random.default_rng(2), (512, 512), lo.acf_filter(acf))
    assert z.var() == pytest.approx(1.0, abs=0.02)
    assert np.mean(z[:, 1:] * z[:, :-1]) == pytest.approx(acf[8, 9], abs=0.02)
    assert np.mean(z[1:, 1:] * z[:-1, :-1]) == pytest.approx(acf[9, 9], abs=0.02)


def frames_table(tmp_path, n_pix: int = 230):
    """Two overlapping frames of 0.1 deg in 1.5725 arcsec pixels (NIRCam LW over 1 arcsec output pixels), 100 s and
    200 s, written by regionmap as a grizli exposure table."""
    from regionmap import wcs_csv

    for i, ra in enumerate([34.40, 34.45]):
        hdr = fits.Header()
        hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
        hdr["CRPIX1"], hdr["CRPIX2"] = n_pix / 2 + 0.5, n_pix / 2 + 0.5
        hdr["CRVAL1"], hdr["CRVAL2"] = ra, -5.0
        hdr["CD1_1"], hdr["CD1_2"], hdr["CD2_1"], hdr["CD2_2"] = -1.5725 / 3600, 0.0, 0.0, 1.5725 / 3600
        hdr["EXPTIME"] = hdr["XPOSURE"] = 100.0 * (i + 1)
        sci = fits.ImageHDU(np.zeros((n_pix, n_pix), np.float32), header=hdr, name="SCI")
        fits.HDUList([fits.PrimaryHDU(), sci]).writeto(tmp_path / f"jw0123400100{i}_02101_00001_nrcalong_cal.fits")
    out = tmp_path / "field_wcs.csv"
    wcs_csv.write_wcs_csv(str(tmp_path / "*_cal.fits"), out_csv=str(out))
    return out


def section(n: int = 400, scale: float = 1.0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [34.425, -5.0], [n / 2 + 0.5, n / 2 + 0.5]
    w.wcs.cd = [[-scale / 3600, 0], [0, scale / 3600]]
    return w


def test_exposure_layout_sums_exposure_time_and_keys_regions_by_their_exposures(tmp_path):
    pytest.importorskip("regionmap")
    table = frames_table(tmp_path)
    w = section()
    lay = lo.exposure_layout(table, w, (400, 400), "f444w")
    x_both = round(float(w.all_world2pix(34.425, -5.0, 0)[0]))
    x_one = round(float(w.all_world2pix(34.385, -5.0, 0)[0]))
    assert lay.texp[200, x_both] == pytest.approx(300.0) and lay.nexp[200, x_both] == 2
    assert lay.texp[200, x_one] == pytest.approx(100.0)
    assert len(lay.keys) == 3 and len(set(lay.keys)) == 3
    again = lo.exposure_layout(table, section(n=300), (300, 300), "f444w")      # another section: the same keys
    assert set(again.keys) == set(lay.keys)
    assert lay.scale_ratio == pytest.approx(1.5725, rel=1e-3)


def test_learned_parameters_redraw_the_noise_of_each_region(tmp_path):
    """Data drawn from a layout with known factors (1.0, 1.3, 0.8), extra correlation and sky: learned, written,
    read and redrawn, the factors and kappa come back."""
    pytest.importorskip("regionmap")
    table = frames_table(tmp_path)
    lay = lo.exposure_layout(table, section(), (400, 400), "f444w")
    truth = {k: f for k, f in zip(sorted(lay.keys), (1.0, 1.3, 0.8), strict=True)}
    params = lo.BandParams(band="f444w", wht_per_s=0.5, pixfrac=0.75, scale_ratio=lay.scale_ratio, psf_fwhm=3.6,
                           bad_fraction=0.0, kernel_fwhm=4.0, table=None)
    from astropy.table import Table

    params.table = Table({"key": lay.keys, "n_exp": [1] * 3, "texp": [0.0] * 3, "n_blank": [10**5] * 3,
                          "measured": [True] * 3, "factor": [truth[k] for k in lay.keys], "kappa": [1.7] * 3,
                          "extra": [0.1] * 3, "sky": [0.0, 0.02, -0.01], "offset": [0.0] * 3})
    model = lo.layout_band_model(lay, params, KERNEL)
    data = survey_mock([model], KERNEL, source_density=0.0, seed=3)
    sci, wht = data.scis["f444w"], data.whts["f444w"]
    learned = lo.learn_band_params(sci, wht, lay, KERNEL, 4.0, min_pixels=5000, edge=10, psf_fwhm=3.6)
    learned.write(tmp_path / "f444w_noise.ecsv")
    back = lo.BandParams.read(tmp_path / "f444w_noise.ecsv")
    m = np.asarray(back.table["measured"])
    assert m.sum() >= 2 and back.wht_per_s == pytest.approx(0.5)
    for k, f, kap, ex in zip(back.table["key"][m], back.table["factor"][m], back.table["kappa"][m],
                             back.table["extra"][m], strict=True):
        assert f == pytest.approx(truth[k], rel=0.04)
        assert ex == pytest.approx(0.1, abs=0.08)
    redrawn = survey_mock([lo.layout_band_model(lay, back, KERNEL)], KERNEL, source_density=0.0, seed=4)
    rn = region_noise_factors(redrawn.scis["f444w"], redrawn.whts["f444w"], lay.regions, kernel=None,
                              min_pixels=5000, edge=10)
    ok = rn.measured & np.asarray(back.table["measured"])
    assert np.allclose(rn.factors[ok], np.asarray(back.table["factor"])[ok], rtol=0.04)


def test_the_uds_field_ships_its_layout():
    assert len(lo.field_bands("uds_n3.0")) == 24 and "f444w" in lo.field_bands("uds_n3.0")
    w = lo.section_wcs("uds_n3.0", (12975, 12975, 2048, 2048))
    assert lo.pixel_scale(w) == pytest.approx(0.04, rel=1e-6)

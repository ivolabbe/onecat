"""onecat noise-maps: the noise model as images for other packages (onecat.noisemaps), from an onecat config or an
aperpy config."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.ndimage import uniform_filter

from onecat import Bands, DetectConfig
from onecat.cli import main
from onecat.noisemaps import noise_maps, write_noise_maps

NAMES = ("f277w", "f356w", "f444w")


def correlated_step_bands(n: int = 320, step: float = 1.4, sky: float = 0.3, seed: int = 4):
    """Three bands of unit weight: noise correlated by a 3 x 3 box (kappa about 2 at the 4 px kernel), `step` times
    higher in the right half, and a sky of `sky` pixel sigma there. The region map marks the halves."""
    rng = np.random.default_rng(seed)
    regions = np.zeros((n, n), np.int64)
    regions[:, n // 2:] = 1
    sigma = np.where(regions == 1, step, 1.0)
    scis = {}
    for b in NAMES:
        z = uniform_filter(rng.normal(size=(n, n)), 3)
        scis[b] = (z / z.std() * sigma + np.where(regions == 1, sky, 0.0)).astype(np.float32)
    whts = {b: np.ones((n, n), np.float32) for b in NAMES}
    return Bands.from_arrays(scis, whts=whts, regions={b: regions for b in NAMES}).remove_bad_pixels(), regions


def half(a: np.ndarray, right: bool) -> np.ndarray:
    n = a.shape[0]
    return a[30:-30, n // 2 + 30:-30] if right else a[30:-30, 30:n // 2 - 30]


def test_noise_maps_give_the_noise_and_sky_of_each_region_at_both_scales():
    bands, _ = correlated_step_bands()
    maps = noise_maps(bands, DetectConfig(region_min_pixels=5000, null_draws=100))
    for m in maps:
        assert np.median(half(m.rms_kernel, True)) / np.median(half(m.rms_kernel, False)) == pytest.approx(1.4, rel=0.06)
        assert abs(np.median(half(m.sci, True))) < 0.05 and abs(np.median(half(m.sci, False))) < 0.05   # sky gone
        for right in (False, True):                          # single pixels: unit width with the pixel rms
            z = half(m.sci, right) / half(m.rms_pixel, right)
            assert 1.4826 * np.median(np.abs(z - np.median(z))) == pytest.approx(1.0, abs=0.05)
        kappa = m.table["kappa"]
        assert np.all((kappa > 1.5) & (kappa < 3.0))         # a 3 x 3 box: the kernel-scale noise is wider
        assert m.table["sky"][1] == pytest.approx(0.3, abs=0.05) and abs(m.table["sky"][0]) < 0.05


def test_write_noise_maps_keeps_the_wcs_and_writes_the_region_tables(tmp_path):
    bands, _ = correlated_step_bands(n=200)
    maps = noise_maps(bands, DetectConfig(region_min_pixels=3000, null_draws=100))
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [34.4, -5.2], [100.5, 100.5], [-1e-5, 1e-5]
    write_noise_maps(maps, tmp_path, w.to_header(), products=("sci", "wht_pixel", "rms_kernel"))
    head = fits.getheader(tmp_path / "f356w_wht_pixel.fits")
    assert head["CRVAL1"] == 34.4 and head["ONC_PROD"] == "wht_pixel" and head["ONC_BAND"] == "f356w"
    wht = fits.getdata(tmp_path / "f356w_wht_pixel.fits")
    assert np.allclose(wht, 1 / maps[1].rms_pixel ** 2)
    assert (tmp_path / "f444w_sci_skysub.fits").exists() and not (tmp_path / "f444w_wht_kernel.fits").exists()
    t = Table.read(tmp_path / "f277w_noise_regions.ecsv")
    assert list(t["region"]) == [0, 1] and {"factor_kernel", "factor_pixel", "kappa", "sky"} <= set(t.colnames)
    doc = json.loads((tmp_path / "noise_maps.json").read_text())
    assert set(doc["bands"]) == set(NAMES) and doc["products"] == ["sci", "wht_pixel", "rms_kernel"]


def test_cli_with_an_onecat_config_writes_the_maps_of_whole_mosaics(tmp_path):
    bands, _ = correlated_step_bands(n=200)
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        fits.PrimaryHDU(sci).writeto(tmp_path / f"{b}_sci.fits")
        fits.PrimaryHDU(wht).writeto(tmp_path / f"{b}_wht.fits")
    (tmp_path / "maps.toml").write_text("""name = "test"
out = "maps"
[data]
sci = "{key}_sci.fits"
wht = "{key}_wht.fits"
[data.bands]
f277w = "f277w"
f356w = "f356w"
f444w = "f444w"
[detect]
region_min_pixels = 3000
null_draws = 100
[maps]
products = ["sci", "wht_kernel"]
""")
    assert main(["noise-maps", str(tmp_path / "maps.toml")]) == 0
    out = tmp_path / "maps"
    assert (out / "f356w_wht_kernel.fits").exists() and (out / "onecat.log").exists()
    assert not (out / "f356w_wht_pixel.fits").exists()


def test_cli_with_an_aperpy_config_writes_next_to_the_detection_image(tmp_path):
    from test_aperpy import write_aperpy_field

    write_aperpy_field(tmp_path)
    assert main(["noise-maps", str(tmp_path), "ALL", "--regions", "none", "--kernel-fwhm", "3"]) == 0
    out = tmp_path / "catalogs" / "ALL_onecat" / "noise_maps"
    doc = json.loads((out / "noise_maps.json").read_text())
    assert doc["nickname"] == "ALL" and doc["kernel_fwhm"] == 3.0 and len(doc["bands"]) == 11
    assert (out / "f444w_sci_skysub.fits").exists() and (out / "f444w_wht_pixel.fits").exists()


def test_phot_image_is_the_inverse_variance_flux_stack_of_the_bands(tmp_path):
    bands, _ = correlated_step_bands(n=200)
    maps = noise_maps(bands, DetectConfig(region_min_pixels=3000, null_draws=100))
    write_noise_maps(maps, tmp_path, products=("phot",))
    ivar = [1 / m.rms_kernel ** 2 for m in maps]
    expect = sum(m.sci * w for m, w in zip(maps, ivar)) / sum(ivar)
    assert np.allclose(fits.getdata(tmp_path / "phot_sci.fits"), expect, rtol=1e-5, atol=1e-7)
    assert np.allclose(fits.getdata(tmp_path / "phot_wht.fits"), sum(ivar), rtol=1e-6)
    head = fits.getheader(tmp_path / "phot_sci.fits")
    assert head["ONC_PROD"] == "phot_sci" and head["ONC_BNDS"] == "f277w,f356w,f444w"
    assert not (tmp_path / "f444w_sci_skysub.fits").exists()          # no per-band images unless asked
    # band weights: one band alone is that band's science
    write_noise_maps(maps, tmp_path / "one", products=("phot",), phot_weights={"f444w": 1.0})
    assert np.allclose(fits.getdata(tmp_path / "one" / "phot_sci.fits"), maps[2].sci, atol=1e-7)
    with pytest.raises(ValueError, match="no band a positive weight"):
        write_noise_maps(maps, tmp_path / "none", products=("phot",), phot_weights={"f444w": 0.0})


def test_cli_writes_the_phot_image_alone(tmp_path):
    bands, _ = correlated_step_bands(n=200)
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        fits.PrimaryHDU(sci).writeto(tmp_path / f"{b}_sci.fits")
        fits.PrimaryHDU(wht).writeto(tmp_path / f"{b}_wht.fits")
    (tmp_path / "phot.toml").write_text("""name = "test"
out = "phot"
[data]
sci = "{key}_sci.fits"
wht = "{key}_wht.fits"
[data.bands]
f277w = "f277w"
f356w = "f356w"
f444w = "f444w"
[detect]
region_min_pixels = 3000
null_draws = 100
[maps]
products = ["phot"]
phot_weights = {f277w = 1, f356w = 1, f444w = 1}
""")
    assert main(["noise-maps", str(tmp_path / "phot.toml")]) == 0
    out = tmp_path / "phot"
    assert (out / "phot_sci.fits").exists() and (out / "phot_wht.fits").exists()
    assert not (out / "f356w_wht_kernel.fits").exists()
    assert json.loads((out / "noise_maps.json").read_text())["phot_weights"] == {"f277w": 1.0, "f356w": 1.0,
                                                                               "f444w": 1.0}
